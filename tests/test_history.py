"""Budget history: what is appended, what is skipped, and the burn rate read back from it."""

import dataclasses
import json
from datetime import date, datetime, timedelta, timezone

import pytest
from conftest import FakeFleet

from compute import cache, collect, config, history
from compute.history import Point
from compute.model import Budget, BudgetKind, FleetSnapshot, ServerSnapshot
from compute.probes import ssh

T0 = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)


def _point(hours: float, used: float, limit: float = 1600.0, account: str = "a1") -> Point:
    return Point(T0 + timedelta(hours=hours), "deucalion", account, used, limit, "node-h")


def test_append_skips_an_unchanged_reading_for_six_hours(tmp_path):
    path = tmp_path / history.HISTORY_NAME
    assert history.append([_point(0, 100), _point(0, 5, account="a2")], path) == 2
    assert history.append([_point(0.25, 100)], path) == 0  # the timer's next tick: same numbers
    assert history.append([_point(0.5, 101)], path) == 1  # usage moved
    assert history.append([_point(1, 101, limit=3200)], path) == 1  # the limit moved
    assert history.append([_point(6.9, 101, limit=3200)], path) == 0
    assert history.append([_point(7, 101, limit=3200)], path) == 1  # 6 h after the last line: written again
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(d["account"], d["used"], d["limit"]) for d in lines] == [
        ("a1", 100.0, 1600.0),
        ("a2", 5.0, 1600.0),
        ("a1", 101.0, 1600.0),
        ("a1", 101.0, 3200.0),
        ("a1", 101.0, 3200.0),
    ]
    assert set(lines[0]) == {"t", "server", "account", "used", "limit", "unit"}
    assert lines[0]["t"] == "2026-10-01T12:00:00+00:00"


def test_a_large_file_loses_the_lines_older_than_180_days(tmp_path, monkeypatch):
    path = tmp_path / history.HISTORY_NAME
    history.append([_point(-24 * 200, 1), _point(-24 * 100, 2)], path)
    monkeypatch.setattr(history, "PRUNE_BYTES", 10)
    history.append([_point(0, 3)], path)
    assert [p.used for p in history.read(path)] == [2.0, 3.0]
    assert not list(tmp_path.glob("*.tmp"))


def test_a_large_file_with_nothing_old_to_drop_is_not_read_whole_on_append(tmp_path, monkeypatch):
    path = tmp_path / history.HISTORY_NAME
    history.append([_point(-24 * 100, 1), _point(-24 * 50, 2)], path)
    monkeypatch.setattr(history, "PRUNE_BYTES", 10)
    inode = path.stat().st_ino
    reads = []
    real_read = history.read
    monkeypatch.setattr(history, "read", lambda p=None, since=None: reads.append(since) or real_read(p, since))
    for hours in (0, 1, 2):
        assert history.append([_point(hours, 3 + hours)], path) == 1
    assert None not in reads  # only the dedupe tail, never the whole file
    assert path.stat().st_ino == inode and len(real_read(path)) == 5


def test_a_reading_is_retried_while_the_lock_is_held_and_a_lost_one_is_reported(tmp_path, monkeypatch, capsys):
    budgets = [Budget(kind=BudgetKind.QUOTA, account="a1", used=5.0, limit=10.0, unit="h", probed_at=T0)]
    real_append = history.append
    timeouts = iter([True, False])

    def busy_once(points, path=None):
        if next(timeouts):
            raise TimeoutError("timed out waiting for cache write lock")
        return real_append(points, path)

    monkeypatch.setattr(history, "append", busy_once)
    assert history.record("deucalion", budgets, tmp_path / history.HISTORY_NAME) == 1
    assert capsys.readouterr().err == ""

    def always_busy(points, path=None):
        raise TimeoutError("timed out waiting for cache write lock")

    monkeypatch.setattr(history, "append", always_busy)
    assert history.record("deucalion", budgets, tmp_path / history.HISTORY_NAME) == 0
    err = capsys.readouterr().err
    assert "warning:" in err and "deucalion" in err and "timed out" in err


def test_read_takes_only_the_tail_it_needs_and_skips_broken_lines(tmp_path, monkeypatch):
    path = tmp_path / history.HISTORY_NAME
    history.append([_point(h, h) for h in range(0, 400, 7)], path)
    with path.open("a") as fh:
        fh.write('{"t": "not a date"}\nhalf a li')
    monkeypatch.setattr(history, "_TAIL_BYTES", 200)
    since = T0 + timedelta(hours=300)
    assert [p.used for p in history.read(path, since=since)] == [float(h) for h in range(0, 400, 7) if h >= 300]
    assert len(history.read(path)) == len(range(0, 400, 7))
    assert history.read(tmp_path / "absent.jsonl") == []


def test_a_line_with_a_number_that_is_not_finite_is_skipped(tmp_path):
    path = tmp_path / history.HISTORY_NAME
    history.append([_point(0, 5)], path)
    with path.open("a") as fh:
        for used, limit in (("NaN", "100"), ("1", "Infinity")):
            fh.write(f'{{"t": "{T0.isoformat()}", "server": "s", "account": "a", "used": {used}, "limit": {limit}}}\n')
    assert [p.used for p in history.read(path)] == [5.0]


def test_burn_is_the_rate_over_the_window_and_the_day_the_limit_is_reached():
    now = T0 + timedelta(days=4)
    rate = history.burn([_point(0, 1400), _point(48, 1450), _point(96, 1500)], now)
    assert rate is not None and rate.per_day == pytest.approx(25.0) and rate.points == 3
    assert rate.runs_out == date(2026, 10, 9)  # 100 node-h left at 25 a day, counted from the last reading
    # Too little to say anything: one reading, or two less than a day apart.
    assert history.burn([_point(0, 1400)], now) is None
    assert history.burn([_point(0, 1400), _point(23, 1450)], now) is None
    # Readings older than the window do not count.
    assert history.burn([_point(-24 * 30, 0), _point(90, 1500)], now) is None
    flat = history.burn([_point(0, 1400), _point(48, 1400)], now)
    assert flat is not None and flat.per_day == 0 and flat.runs_out is None


def test_burn_uses_only_the_readings_after_a_counter_reset():
    """Meluxina's quota starts again every month: the drop is not negative usage."""
    now = T0 + timedelta(days=5)
    points = [_point(0, 120, 140), _point(24, 130, 140), _point(48, 2, 140), _point(72, 12, 140), _point(96, 22, 140)]
    rate = history.burn(points, now)
    assert rate is not None and rate.per_day == pytest.approx(10.0) and rate.points == 3
    assert rate.since == T0 + timedelta(hours=48)
    assert rate.runs_out == date(2026, 10, 17)  # (140 - 22) / 10 = 11.8 days after the last reading
    assert history.burn(points[:3], now) is None  # one reading since the reset


def test_readings_in_another_unit_do_not_enter_the_rate(tmp_path):
    """A registry that moves an account from core-h to GPU-h leaves readings on the old scale behind."""
    path = tmp_path / "budget_history.jsonl"
    old = [dataclasses.replace(_point(h, used), unit="gpu-core-h") for h, used in ((0, 44800), (48, 46400))]
    history.append([*old, _point(60, 1460), _point(96, 1500)], path)
    row = Budget(BudgetKind.QUOTA, account="a1", used=1500.0, limit=1600.0, unit="node-h")
    history.attach([ServerSnapshot("deucalion", budgets=[row])], now=T0 + timedelta(days=4), path=path)
    assert row.burn_per_day == pytest.approx(40.0 / 1.5)  # the two node-h readings, 36 h apart


def _alerts(budget: Budget) -> list[str]:
    cfg = config.parse_cluster({"name": "deucalion", "ssh": "deucalion"}, stem="deucalion")
    snap = ServerSnapshot(name="deucalion", reachable=True, budgets=[budget])
    collect.derive_alerts(cfg, snap)
    return [a.message for a in snap.alerts if a.code == "budget_runs_out"]


def test_budget_runs_out_fires_when_the_grant_is_empty_before_it_ends():
    read_at = datetime(2026, 10, 12, tzinfo=timezone.utc)
    grant = Budget(kind=BudgetKind.QUOTA, grant="proj1", account="a1", used=1590, limit=1600, unit="node-h", frac=0.5)
    grant.probed_at, grant.burn_per_day, grant.runs_out = read_at, 12.5, date(2026, 10, 20)
    assert _alerts(dataclasses.replace(grant, ends=date(2026, 12, 31))) == [
        "deucalion: grant proj1 runs out on 2026-10-20 at 12.5 node-h/day (7-day rate)"
    ]
    assert _alerts(dataclasses.replace(grant, ends=date(2026, 10, 20))) == []  # lasts to its last day
    # No end date: only a projection inside the next 14 days counts.
    assert len(_alerts(grant)) == 1
    assert _alerts(dataclasses.replace(grant, runs_out=date(2026, 11, 30))) == []
    assert _alerts(dataclasses.replace(grant, burn_per_day=None, runs_out=None)) == []


def test_a_monthly_quota_runs_out_early_only_before_its_next_refill():
    # Read on 12 October, so the quota refills on 1 November; the grant itself ends in April.
    read_at = datetime(2026, 10, 12, tzinfo=timezone.utc)
    quota = Budget(kind=BudgetKind.QUOTA, grant="p1", account="p1", used=100, limit=140, unit="node-h", frac=0.71)
    quota.probed_at, quota.burn_per_day, quota.resets, quota.ends = read_at, 2.5, "monthly", date(2027, 4, 1)
    assert len(_alerts(dataclasses.replace(quota, runs_out=date(2026, 10, 26)))) == 1
    assert _alerts(dataclasses.replace(quota, runs_out=date(2026, 11, 1))) == []  # lasts to the refill
    assert _alerts(dataclasses.replace(quota, runs_out=date(2026, 11, 20))) == []  # a plain grant would alert here
    # The grant ends before the refill: lasting to the end date is enough.
    assert _alerts(dataclasses.replace(quota, ends=date(2026, 10, 20), runs_out=date(2026, 10, 20))) == []
    assert len(_alerts(dataclasses.replace(quota, ends=date(2026, 10, 20), runs_out=date(2026, 10, 15)))) == 1
    # December rolls over into January of the next year.
    december = dataclasses.replace(quota, probed_at=datetime(2026, 12, 2, tzinfo=timezone.utc))
    assert len(_alerts(dataclasses.replace(december, runs_out=date(2026, 12, 31)))) == 1
    assert _alerts(dataclasses.replace(december, runs_out=date(2027, 1, 1))) == []


def test_a_probed_budget_is_recorded_once_and_the_rate_is_on_every_row_read_back(fixture_dir, probe_text, monkeypatch):
    routes = {("meluxina", "queue"): "queue/meluxina_queue.txt", ("meluxina", "budget"): "budget/meluxina_probe.txt"}
    monkeypatch.setattr(ssh, "run", FakeFleet(probe_text, routes).run)
    cfg = next(c for c in config.load_clusters(fixture_dir) if c.name == "meluxina")
    first = collect.collect([cfg])
    assert [(p.account, p.used, p.limit, p.unit) for p in history.read()] == [
        ("p1", 60.0, 140.0, "node-h"),
        ("p2", 35.0, 140.0, "node-h"),
    ]
    collect.collect([cfg], previous=first)  # a second run moments later adds nothing
    assert len(history.read()) == 2

    # Two days earlier p1 stood at 40: 10 node-h a day, 80 left.
    read_at = first.servers[0].budgets[0].probed_at
    history.append([Point(read_at - timedelta(days=2), "meluxina", "p1", 40.0, 140.0, "node-h")], history.history_path())
    path = cache.write(first)
    restored = cache.load_cache(path)
    p1, p2 = restored.servers[0].budgets
    assert p1.burn_per_day == pytest.approx(10.0) and p1.runs_out == (read_at + timedelta(days=8)).date()
    assert p2.burn_per_day is None and p2.runs_out is None
    # Derived, so neither the cache file nor --json carries it.
    assert "burn_per_day" not in json.loads(path.read_text())["servers"][0]["budgets"][0]
    assert restored == FleetSnapshot.from_json(restored.to_json())
