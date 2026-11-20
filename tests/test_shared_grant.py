"""A grant several sites draw on: the limit sits on one site's row, the usage is everybody's.

Each site is probed and cached alone and reports only what was used there. ``collect.settle`` runs on the
fleet and makes the row with the limit say what is left of the grant.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from compute import cache, collect, history
from compute.history import Point
from compute.model import Alert, Budget, BudgetKind, FleetSnapshot, ServerSnapshot, Severity
from compute.probes import budget as budget_probe
from compute.render import terminal

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)


def _fleet(own: float = 600.0, north: float | None = 1000.0, south: float = 0.0) -> list[ServerSnapshot]:
    """``basalt`` holds a grant of 2000 GPU-h; ``basalt-north`` and ``basalt-south`` draw on it."""
    grant = Budget(BudgetKind.QUOTA, grant="g1", account="g1", used=own, limit=2000.0, unit="gpu-h", frac=own / 2000.0)
    grant.ends, grant.grant_state, grant.probed_at = date(2027, 1, 11), "active", NOW
    other = Budget(BudgetKind.QUOTA, grant="g2", account="g2", used=10.0, limit=100.0, unit="gpu-h", frac=0.1)
    servers = [ServerSnapshot("basalt", reachable=True, budgets=[grant, other])]
    for name, used in (("basalt-north", north), ("basalt-south", south)):
        kind = BudgetKind.POOLED if used is not None else BudgetKind.ERROR
        row = Budget(kind, grant="g1", account="g1", used=used, unit="gpu-h", pool="basalt", probed_at=NOW)
        servers.append(ServerSnapshot(name, reachable=True, budgets=[row]))
    return servers


def test_the_row_with_the_limit_counts_what_every_site_used():
    servers = _fleet()
    grant, other = servers[0].budgets
    assert budget_probe.share_pools(servers) == [(servers[0], grant)]
    assert (grant.used, grant.pool_used, grant.spent, grant.frac) == (600.0, 1000.0, 1600.0, 0.8)
    assert (other.pool_used, other.spent, other.frac) == (None, 10.0, 0.1)  # no site draws on the second grant
    assert [s.budgets[0].pool_used for s in servers[1:]] == [None, None]
    budget_probe.share_pools(servers)  # a second pass adds nothing twice
    assert (grant.used, grant.pool_used, grant.frac) == (600.0, 1000.0, 0.8)

    # A site whose usage could not be read counts as nothing; its own row says that it was not read.
    unread = _fleet(north=None)
    budget_probe.share_pools(unread)
    assert (unread[0].budgets[0].pool_used, unread[0].budgets[0].frac) == (0.0, 0.3)

    # Part of the fleet (one server probed alone) says nothing about the others: the row keeps what it had.
    alone = _fleet()[:1]
    alone[0].budgets[0].pool_used, alone[0].budgets[0].frac = 900.0, 0.75
    assert budget_probe.share_pools(alone) == []
    assert (alone[0].budgets[0].pool_used, alone[0].budgets[0].frac) == (900.0, 0.75)


def test_every_view_shows_what_is_left_of_the_whole_grant():
    servers = _fleet()
    collect.settle(servers, now=NOW)
    headers, rows = terminal.budget_table(FleetSnapshot(servers=servers))
    grant_row = dict(zip(headers, rows[0]))
    assert grant_row["REMAINING"] == "400 gpu-h (20%)"
    assert grant_row["USAGE"].endswith("80%  1.6k/2.0k gpu-h (600 here)")
    assert terminal.quota_sum(servers[0]) == (1610.0, 2100.0, "gpu-h")  # the total over both grants counts it too
    assert terminal.budget_short(servers[0].budgets[0], servers[0]).text == "1.6k/2.0k gpu-h"
    assert dict(zip(headers, rows[3]))["REMAINING"] == "basalt pool"  # a drawing site still points at the owner


def test_the_usage_warning_counts_every_site_and_replaces_the_one_from_a_single_site():
    servers = _fleet(own=600.0, north=1300.0)  # 30 % from this site alone, 95 % with the others
    owner = servers[0]
    stale = Alert("budget_high", Severity.WARN, "basalt: grant g1 91% consumed")  # written by an earlier pass
    note = Alert("unlisted_account", Severity.WARN, "basalt: the site reports account g9")
    owner.alerts = [stale, note]
    collect.settle(servers, now=NOW)
    assert [(a.code, a.message) for a in owner.alerts] == [
        ("budget_high", "basalt: grant g1 95% consumed"),
        ("unlisted_account", "basalt: the site reports account g9"),
    ]
    assert (owner.budgets[0].severity, owner.severity) == (Severity.WARN, Severity.WARN)
    collect.settle(servers, now=NOW)
    assert [a.code for a in owner.alerts] == ["budget_high", "unlisted_account"]

    # Usage that falls back under the threshold takes the warning away again.
    servers[1].budgets[0].used = 100.0
    collect.settle(servers, now=NOW)
    assert [a.code for a in owner.alerts] == ["unlisted_account"]


def test_the_run_out_date_uses_the_rate_of_every_site(tmp_path):
    path = tmp_path / "budget_history.jsonl"
    servers = _fleet()
    two_days_ago = NOW - timedelta(days=2)
    history.append(
        [
            Point(two_days_ago, "basalt", "g1", 500.0, 2000.0, "gpu-h"),
            Point(NOW, "basalt", "g1", 600.0, 2000.0, "gpu-h"),
            Point(two_days_ago, "basalt-north", "g1", 800.0, None, "gpu-h"),
        ],
        path,
    )
    assert history.record("basalt-north", servers[1].budgets, path) == 1  # a drawing site's reading is kept, without a limit
    assert [(p.server, p.used, p.limit) for p in history.read(path)][-1] == ("basalt-north", 1000.0, None)

    collect.settle(servers, now=NOW, history_path=path)
    grant = servers[0].budgets[0]
    assert grant.burn_per_day == pytest.approx(150.0)  # 50 a day here, 100 a day at the other site
    assert grant.runs_out == date(2026, 12, 5)  # 400 left at 150 a day
    assert servers[1].budgets[0].burn_per_day is None  # a drawing row shows no rate of its own

    alone = _fleet()[:1]
    history.attach(alone, now=NOW, path=path)
    assert alone[0].budgets[0].burn_per_day == pytest.approx(50.0)  # one server by itself knows its own rate only


def test_reading_the_cache_settles_the_fleet(tmp_path):
    cache_file = tmp_path / "last.json"
    cache.write(FleetSnapshot(generated_at=NOW, servers=_fleet()), cache_file)
    loaded = cache.load_cache(cache_file)
    grant = loaded.servers[0].budgets[0]
    assert (grant.used, grant.pool_used, grant.frac) == (600.0, 1000.0, 0.8)
    assert loaded.to_json()["servers"][0]["budgets"][0]["pool_used"] == 1000.0


def test_the_budget_command_shows_the_whole_grant_also_for_one_site_alone(tmp_path, monkeypatch, capsys):
    from conftest import FakeFleet

    from compute import cli, config
    from compute.probes import ssh

    registry = tmp_path / "clusters"
    registry.mkdir()
    head = "scheduler: slurm\nfs_root: /p\nbudget_probe: quota-tool\nallocations:\n  g1:\n    account: g1\n    units: gpu-h\n"
    (registry / "basalt.yaml").write_text(f"name: basalt\nssh: basalt\n{head}    limit: 2000\n    current: true\n")
    (registry / "basalt-north.yaml").write_text(f"name: basalt-north\nssh: north\n{head}    pool: basalt\n")
    replies = {"own": "account=g1 used=600 unit=gpu-h\n", "north": "account=g1 used=1000 unit=gpu-h\n"}
    fleet = FakeFleet(replies.__getitem__, {("basalt", "budget"): "own", ("north", "budget"): "north"})
    monkeypatch.setattr(ssh, "run", fleet.run)
    monkeypatch.setenv(config.CONFIG_ENV, str(registry))

    assert cli.main(["budget", "--color", "never"]) == 0
    assert "400 gpu-h (20%)" in capsys.readouterr().out
    # One site alone: the other site's usage comes from the cache and is still counted.
    assert cli.main(["budget", "basalt", "--color", "never"]) == 0
    out = capsys.readouterr().out
    assert "400 gpu-h (20%)" in out and "(600 here)" in out
    assert cli.main(["budget", "basalt", "--cached", "--color", "never"]) == 0
    assert "400 gpu-h (20%)" in capsys.readouterr().out
