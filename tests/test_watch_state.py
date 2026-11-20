"""Scheduling tests for the non-blocking watch controller.

The schedule runs on a fake monotonic clock, but the probes and cache writes run in real worker
threads, so the tests wait for them with wall-clock limits.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from threading import Event

import pytest
from conftest import FakeFleet

from compute import cache, cli, config, refresh
from compute.config import ClusterConfig
from compute.model import (
    BUDGET,
    GPUS,
    JOBS,
    NODES,
    Alert,
    Budget,
    BudgetKind,
    FleetSnapshot,
    Kind,
    SectionStatus,
    ServerSnapshot,
    Severity,
)
from compute.probes import ssh
from compute.watch_state import WatchController


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _cluster(name: str, *, kind: Kind = Kind.SLURM) -> ClusterConfig:
    return ClusterConfig(name=name, kind=kind, ssh=name, node_overview=[] if kind is Kind.SLURM else None)


def _row(cfg: ClusterConfig, *, reachable: bool = True, error: str | None = None) -> ServerSnapshot:
    return ServerSnapshot(
        name=cfg.name,
        kind=cfg.kind,
        reachable=reachable,
        error=error,
        probed_at=datetime.now(),
    )


WALL = datetime(2026, 10, 12, 12, 0, 0, tzinfo=timezone.utc)


def _wall(clock: FakeClock):
    """A wall clock that moves with the fake monotonic one, for the stamps the probe gate reads."""
    return lambda: WALL + timedelta(seconds=clock.now)


def _down(cfg: ClusterConfig, at: datetime, failures: int) -> ServerSnapshot:
    """An unreachable row the way the gated probe returns it: the failed connection is counted on
    the row's ``link``, which is where the backoff is read from; the watch keeps no count of its own."""
    row = _row(cfg, reachable=False, error="offline")
    row.link = SectionStatus(last_attempt_at=at, error="offline", failures=failures, failure_kind="transport")
    return row


def _settle(controller: WatchController, *, timeout: float = 1.0) -> list[ServerSnapshot]:
    deadline = time.monotonic() + timeout
    changed: list[ServerSnapshot] = []
    while time.monotonic() < deadline:
        changed.extend(controller.tick())
        if not controller.in_flight:
            return changed
        time.sleep(0.001)
    raise AssertionError(f"controller did not settle; still probing {controller.in_flight}")


def _wait_for(controller: WatchController, predicate, *, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        controller.tick()
        if predicate():
            return
        time.sleep(0.001)
    raise AssertionError("controller condition was not reached")


@pytest.fixture
def make_controller():
    controllers: list[WatchController] = []

    def make(*args, **kwargs) -> WatchController:
        controller = WatchController(*args, **kwargs)
        controllers.append(controller)
        return controller

    yield make
    for controller in controllers:
        controller.stop()


def test_cached_rows_are_immediately_visible_in_stable_fleet_order(make_controller):
    clock = FakeClock()
    vale = _cluster("vale")
    meluxina = _cluster("meluxina")
    oak = _cluster("oak", kind=Kind.BOX)
    elm = _cluster("elm", kind=Kind.BOX)
    cached = FleetSnapshot(
        generated_at=datetime.now() - timedelta(minutes=2),
        scope=[BUDGET, GPUS, JOBS, NODES],
        servers=[_row(oak), _row(vale), _row(elm), _row(meluxina)],
    )

    controller = make_controller([oak, vale, elm, meluxina], previous=cached, probe=lambda *_a, **_kw: None, clock=clock)

    assert [row.name for row in controller.snapshot.servers] == ["meluxina", "vale", "elm", "oak"]
    assert controller.snapshot.generated_at == cached.generated_at
    assert controller.snapshot.scope == [BUDGET, GPUS, JOBS, NODES]
    assert controller.next_due == 0.0  # legacy rows have no trustworthy per-section freshness


def test_a_cached_row_of_a_server_no_longer_in_the_registry_is_not_shown(make_controller):
    vale = _cluster("vale")
    removed = _cluster("removed")
    cached = FleetSnapshot(scope=[BUDGET, GPUS, JOBS, NODES], servers=[_row(removed), _row(vale)])

    controller = make_controller([vale], previous=cached, probe=lambda *_a, **_kw: None, clock=FakeClock())

    assert [row.name for row in controller.snapshot.servers] == ["vale"]


def test_a_partial_cache_never_narrows_the_sections_watch_collects(make_controller):
    cfg = _cluster("vale")
    cached = FleetSnapshot(scope=[JOBS], servers=[_row(cfg)])
    calls: list[set[str]] = []

    def probe(cfg, scope, *, previous, cancel_event):
        calls.append(scope)
        return _row(cfg)

    controller = make_controller([cfg], previous=cached, probe=probe, persist=lambda _snap: None)
    controller.tick()
    _settle(controller)

    assert calls == [{JOBS, NODES, BUDGET}]
    assert controller.snapshot.scope == [BUDGET, GPUS, JOBS, NODES]


def test_fresh_section_metadata_delays_only_those_sections(make_controller):
    clock = FakeClock()
    cfg = _cluster("vale")
    stamp = datetime.now()
    cached_row = _row(cfg)
    cached_row.section_status = {
        JOBS: SectionStatus(last_attempt_at=stamp, last_success_at=stamp),
        NODES: SectionStatus(last_attempt_at=stamp, last_success_at=stamp),
        BUDGET: SectionStatus(last_attempt_at=stamp, last_success_at=stamp),
    }
    calls: list[set[str]] = []

    def probe(cfg, scope, *, previous, cancel_event):
        calls.append(scope)
        return _row(cfg)

    controller = make_controller(
        [cfg], previous=FleetSnapshot(scope=[JOBS], servers=[cached_row]), probe=probe, persist=lambda _snap: None, clock=clock
    )
    controller.tick()
    assert calls == []
    assert 50 < (controller.next_due or 0) <= 60  # held by the cached stamps, which are a moment old by now

    clock.advance(61)
    controller.tick()
    _settle(controller)
    assert calls == [{JOBS, NODES}]


def test_a_fast_completion_is_applied_while_another_server_is_still_slow(make_controller):
    clock = FakeClock()
    vale, elm = _cluster("vale"), _cluster("elm", kind=Kind.BOX)
    slow_started, release_slow = Event(), Event()

    def probe(cfg, scope, *, previous, cancel_event):
        if cfg.name == "vale":
            slow_started.set()
            release_slow.wait(1)
        return _row(cfg)

    controller = make_controller([vale, elm], probe=probe, persist=lambda _snap: None, clock=clock)
    controller.tick()
    assert slow_started.wait(1)

    deadline = time.monotonic() + 1
    changed: list[ServerSnapshot] = []
    while time.monotonic() < deadline and not changed:
        changed = controller.tick()
        time.sleep(0.001)
    assert [row.name for row in changed] == ["elm"]
    assert controller.in_flight == ("vale",)

    release_slow.set()
    assert [row.name for row in _settle(controller)] == ["vale"]


def test_a_late_old_completion_cannot_move_the_fleet_timestamp_backward(make_controller):
    older = _cluster("a-slow")
    newer = _cluster("b-fast")
    old_stamp = datetime.now()
    new_stamp = old_stamp + timedelta(seconds=1)
    slow_started, release_slow = Event(), Event()

    def probe(cfg, scope, *, previous, cancel_event):
        row = _row(cfg)
        if cfg.name == "a-slow":
            row.probed_at = old_stamp
            slow_started.set()
            release_slow.wait(1)
        else:
            row.probed_at = new_stamp
        return row

    controller = make_controller([older, newer], probe=probe, persist=lambda _snap: None)
    controller.tick()
    assert slow_started.wait(1)
    _wait_for(controller, lambda: controller.snapshot.generated_at == new_stamp)

    release_slow.set()
    _settle(controller)
    assert controller.snapshot.generated_at == new_stamp


def test_due_sections_share_one_probe_and_budgets_run_on_the_gate_interval(make_controller):
    clock = FakeClock()
    cfg = _cluster("elm", kind=Kind.BOX)
    calls: list[frozenset[str]] = []

    def probe(cfg, scope, *, previous, cancel_event):
        calls.append(frozenset(scope))
        return _row(cfg)

    controller = make_controller([cfg], interval=60, probe=probe, persist=lambda _snap: None, clock=clock)
    controller.tick()
    _settle(controller)
    assert calls == [frozenset({JOBS, GPUS, BUDGET})]

    clock.advance(60)
    controller.tick()
    _settle(controller)
    assert calls[-1] == frozenset({JOBS, GPUS})

    clock.advance(720)  # 780 s after the first probe: the gate's general budget interval
    controller.tick()
    _settle(controller)
    assert calls[-1] == frozenset({JOBS, GPUS, BUDGET})
    assert len(calls) == 3


def test_unreachable_backoff_escalates_and_manual_refresh_bypasses_it(make_controller):
    clock = FakeClock()
    cfg = _cluster("vale")
    outcomes = iter((False, False, True, True))
    calls: list[float] = []
    wall = _wall(clock)

    def probe(cfg, scope, *, previous, cancel_event):
        calls.append(clock.now)
        if not next(outcomes):
            return _down(cfg, wall(), failures=len(calls))
        row = _row(cfg)
        row.link = SectionStatus(last_attempt_at=wall(), last_success_at=wall())
        return row

    controller = make_controller([cfg], interval=60, probe=probe, persist=lambda _snap: None, clock=clock, wall=wall)
    controller.tick()
    _settle(controller)
    assert calls == [0]
    assert controller.last_error == {}  # expected probe failures are already present on the row

    clock.advance(59)
    controller.tick()
    assert calls == [0]
    clock.advance(1)
    controller.tick()
    _settle(controller)
    assert calls == [0, 60]
    assert controller.next_due == 180  # the second failure in a row: held 120 s

    clock.advance(10)
    controller.refresh()
    _settle(controller)
    assert calls == [0, 60, 70]  # manual ignores the pending 120-second retry delay

    clock.advance(60)
    controller.tick()
    _settle(controller)
    assert calls == [0, 60, 70, 130]  # success reset the retry delay to the normal cadence


def test_unreachable_backoff_caps_at_five_minutes(make_controller):
    clock = FakeClock()
    cfg = _cluster("vale")
    calls: list[float] = []
    wall = _wall(clock)

    def probe(cfg, scope, *, previous, cancel_event):
        calls.append(clock.now)
        return _down(cfg, wall(), failures=len(calls))

    controller = make_controller([cfg], probe=probe, persist=lambda _snap: None, clock=clock, wall=wall)
    expected_due = (60, 180, 420, 720, 1020)
    for due in expected_due:
        controller.tick()
        _settle(controller)
        assert controller.next_due == due
        clock.advance(due - clock.now)

    assert calls == [0, 60, 180, 420, 720]


def test_an_unreachable_fast_probe_gates_a_budget_that_becomes_due(make_controller):
    clock = FakeClock()
    cfg = _cluster("vale")
    outcomes = iter((True, False, True))
    calls: list[tuple[float, set[str]]] = []
    wall = _wall(clock)

    def probe(cfg, scope, *, previous, cancel_event):
        calls.append((clock.now, scope))
        return _row(cfg) if next(outcomes) else _down(cfg, wall(), failures=1)

    controller = make_controller([cfg], interval=770, probe=probe, persist=lambda _snap: None, clock=clock, wall=wall)
    controller.tick()
    _settle(controller)
    clock.advance(770)
    controller.tick()
    _settle(controller)
    assert calls[-1] == (770, {JOBS, NODES})

    clock.advance(10)  # budget is due (780 s), but the whole server backs off until t=830
    controller.tick()
    assert len(calls) == 2
    clock.advance(50)
    controller.tick()
    _settle(controller)
    assert calls[-1] == (830, {JOBS, NODES, BUDGET})


def test_pause_blocks_regular_work_but_manual_refresh_and_resume_still_work(make_controller):
    clock = FakeClock()
    cfg = _cluster("vale")
    calls: list[set[str]] = []

    def probe(cfg, scope, *, previous, cancel_event):
        calls.append(scope)
        return _row(cfg)

    controller = make_controller([cfg], probe=probe, persist=lambda _snap: None, clock=clock)
    assert controller.toggle_pause() is True
    controller.tick()
    assert calls == []

    controller.refresh()
    _settle(controller)
    assert len(calls) == 1
    clock.advance(600)
    controller.tick()
    assert len(calls) == 1

    assert controller.toggle_pause() is False
    _settle(controller)
    assert len(calls) == 2


def test_pausing_does_not_discard_a_result_already_in_flight(make_controller):
    cfg = _cluster("vale")
    started, release = Event(), Event()

    def probe(cfg, scope, *, previous, cancel_event):
        started.set()
        release.wait(1)
        row = _row(cfg)
        row.capacity.jobs_running = 4
        return row

    controller = make_controller([cfg], probe=probe, persist=lambda _snap: None)
    controller.tick()
    assert started.wait(1)
    assert controller.toggle_pause() is True
    release.set()

    changed = _settle(controller)
    assert [row.name for row in changed] == ["vale"]
    assert controller.snapshot.servers[0].capacity.jobs_running == 4
    assert controller.in_flight == ()


def test_refresh_waits_for_an_existing_server_probe_instead_of_overlapping(make_controller):
    cfg = _cluster("vale")
    started, release = Event(), Event()
    active = 0
    maximum_active = 0
    calls = 0

    def probe(cfg, scope, *, previous, cancel_event):
        nonlocal active, maximum_active, calls
        calls += 1
        active += 1
        maximum_active = max(maximum_active, active)
        if calls == 1:
            started.set()
            release.wait(1)
        active -= 1
        return _row(cfg)

    controller = make_controller([cfg], probe=probe, persist=lambda _snap: None)
    controller.tick()
    assert started.wait(1)
    controller.refresh()
    assert calls == 1
    release.set()
    _settle(controller)

    # The queued manual request is dispatched only after tick observes the first completion.
    _settle(controller)
    assert calls == 2
    assert maximum_active == 1


def test_persistence_gets_only_the_completed_scope_and_no_stale_previous(make_controller):
    cfg = _cluster("elm", kind=Kind.BOX)
    persisted: list[FleetSnapshot] = []

    def probe(cfg, scope, *, previous, cancel_event):
        return _row(cfg)

    controller = make_controller([cfg], probe=probe, persist=persisted.append)
    controller.tick()
    _settle(controller)

    _wait_for(controller, lambda: bool(persisted))

    assert len(persisted) == 1
    assert persisted[0].scope == [BUDGET, GPUS, JOBS]
    assert [row.name for row in persisted[0].servers] == ["elm"]


def test_a_cache_write_error_does_not_discard_the_live_result(make_controller):
    cfg = _cluster("vale")

    def probe(cfg, scope, *, previous, cancel_event):
        row = _row(cfg)
        row.capacity.jobs_running = 3
        return row

    def persist(_snapshot):
        raise OSError("disk full")

    controller = make_controller([cfg], probe=probe, persist=persist)
    controller.tick()
    _settle(controller)

    _wait_for(controller, lambda: bool(controller.last_error))

    assert controller.snapshot.servers[0].capacity.jobs_running == 3
    assert controller.last_error == {"vale": "cache write failed: OSError: disk full"}


def test_blocking_persistence_never_blocks_tick_refresh_or_stop(make_controller):
    cfg = _cluster("vale")
    probe_finished, persist_started, release_persist = Event(), Event(), Event()

    def probe(cfg, scope, *, previous, cancel_event):
        probe_finished.set()
        return _row(cfg)

    def persist(_snapshot):
        persist_started.set()
        release_persist.wait(5)  # a call that waited for this write would take 5 s, ten times the bound below

    controller = make_controller([cfg], probe=probe, persist=persist)
    controller.tick()
    assert probe_finished.wait(1)

    deadline = time.monotonic() + 1
    while not persist_started.is_set() and time.monotonic() < deadline:
        before = time.monotonic()
        controller.tick()
        assert time.monotonic() - before < 0.5
    assert persist_started.is_set()

    before = time.monotonic()
    controller.refresh()
    assert time.monotonic() - before < 0.5
    before = time.monotonic()
    controller.stop()
    assert time.monotonic() - before < 0.5

    release_persist.set()
    assert controller.finish_stop(timeout=1.5) == ()


def test_an_unexpected_probe_error_retains_cached_data_and_is_reported(make_controller):
    clock = FakeClock()
    cfg = ClusterConfig(name="vale", ssh="vale", node_overview=None)
    cached_row = _row(cfg)
    cached_row.capacity.jobs_running = 7
    success_at = datetime.now(timezone.utc) - timedelta(seconds=30)
    cached_row.section_status = {
        JOBS: SectionStatus(last_attempt_at=success_at, last_success_at=success_at),
        BUDGET: SectionStatus(last_attempt_at=success_at, last_success_at=success_at),
    }
    cached = FleetSnapshot(scope=[JOBS], servers=[cached_row])
    persisted: list[FleetSnapshot] = []

    def broken_probe(*_args, **_kwargs):
        raise RuntimeError("bad parser")

    controller = make_controller([cfg], previous=cached, probe=broken_probe, persist=persisted.append, clock=clock)
    clock.advance(31)
    controller.tick()
    _settle(controller)

    row = controller.snapshot.servers[0]
    assert row.capacity.jobs_running == 7
    assert controller.last_error == {"vale": "unexpected probe error: RuntimeError: bad parser"}
    assert row.section_status[JOBS].last_success_at == success_at
    assert row.section_status[JOBS].last_attempt_at > success_at
    assert "bad parser" in row.section_status[JOBS].error
    _wait_for(controller, lambda: bool(persisted))
    assert persisted[0].scope == [JOBS]
    assert persisted[0].servers[0].section_status[JOBS].last_success_at == success_at


def test_an_unexpected_probe_error_keeps_the_sections_attempt_number(make_controller):
    clock = FakeClock()
    cfg = ClusterConfig(name="vale", ssh="vale", node_overview=None)
    cached_row = _row(cfg)
    stamp = datetime.now(timezone.utc) - timedelta(seconds=90)
    cached_row.section_status = {JOBS: SectionStatus(last_attempt_at=stamp, last_success_at=stamp, attempt_seq=4)}

    def broken_probe(*_args, **_kwargs):
        raise RuntimeError("bad parser")

    controller = make_controller(
        [cfg],
        previous=FleetSnapshot(scope=[JOBS], servers=[cached_row]),
        probe=broken_probe,
        persist=lambda _snap: None,
        clock=clock,
    )
    controller.tick()
    _settle(controller)
    status = controller.snapshot.servers[0].section_status[JOBS]
    assert "bad parser" in status.error and status.attempt_seq == 4


def test_a_merged_row_has_the_alerts_of_the_data_it_keeps(make_controller):
    cfg = _cluster("vale")
    stamp = datetime.now(timezone.utc)
    cached_row = _row(cfg)
    cached_row.budgets = [Budget(kind=BudgetKind.QUOTA, grant="g1", used=130.0, limit=140.0, frac=130 / 140)]
    cached_row.alerts = [Alert("budget_high", Severity.WARN, "vale: grant g1 93% consumed")]
    cached_row.severity = Severity.WARN
    cached_row.section_status = {BUDGET: SectionStatus(last_attempt_at=stamp, last_success_at=stamp)}
    calls: list[set[str]] = []

    def probe(cfg, scope, *, previous, cancel_event):
        calls.append(scope)
        row = _row(cfg)
        row.severity = Severity.OK  # derived by the probe from its own default budget
        return row

    controller = make_controller(
        [cfg], previous=FleetSnapshot(scope=[BUDGET], servers=[cached_row]), probe=probe, persist=lambda _snap: None
    )
    controller.tick()
    _settle(controller)
    row = controller.snapshot.servers[0]
    assert calls == [{JOBS, NODES}] and row.budgets[0].used == 130.0
    assert [a.code for a in row.alerts] == ["budget_high"] and row.severity is Severity.WARN


def test_a_budget_another_process_stored_meanwhile_replaces_the_watchs_older_one(make_controller):
    """The probe asked for the queue; its result carries the cache's budget, which an `hpc budget`
    refreshed after the watch read the cache. The newer attempt on the budget wins."""
    cfg = _cluster("vale")
    earlier = datetime.now(timezone.utc) - timedelta(minutes=10)
    later = earlier + timedelta(minutes=5)

    def quota(used: float) -> list[Budget]:
        return [Budget(kind=BudgetKind.QUOTA, grant="g1", used=used, limit=140.0, frac=used / 140)]

    cached_row = _row(cfg)
    cached_row.budgets = quota(10.0)
    cached_row.section_status = {BUDGET: SectionStatus(earlier, earlier, attempt_seq=1)}

    def probe(cfg, scope, *, previous, cancel_event):
        row = _row(cfg)
        row.budgets = quota(20.0)
        row.section_status = {BUDGET: SectionStatus(later, later, attempt_seq=2)}
        row.section_status.update({section: SectionStatus(later, later, attempt_seq=1) for section in scope})
        return row

    controller = make_controller(
        [cfg], previous=FleetSnapshot(scope=[BUDGET], servers=[cached_row]), probe=probe, persist=lambda _snap: None
    )
    controller.tick()
    _settle(controller)
    row = controller.snapshot.servers[0]
    assert row.budgets[0].used == 20.0 and row.section_status[BUDGET].attempt_seq == 2


def test_a_malformed_probe_result_is_isolated_to_its_server(make_controller):
    cfg = _cluster("vale")

    def malformed_probe(*_args, **_kwargs):
        return object()

    controller = make_controller([cfg], probe=malformed_probe, persist=lambda _snap: None)
    controller.tick()
    _settle(controller)

    assert controller.snapshot.servers[0].name == "vale"
    assert "unexpected probe error: AttributeError" in controller.last_error["vale"]


def test_stop_is_nonblocking_and_running_probe_observes_cancellation(make_controller):
    cfg = _cluster("vale")
    started, observed = Event(), Event()

    def probe(cfg, scope, *, previous, cancel_event):
        started.set()
        if cancel_event.wait(5):
            observed.set()
        return _row(cfg, reachable=False, error="cancelled")

    controller = make_controller([cfg], probe=probe, persist=lambda _snap: None)
    controller.tick()
    assert started.wait(1)

    before = time.monotonic()
    controller.stop()
    elapsed = time.monotonic() - before
    assert elapsed < 0.5
    assert observed.wait(1)
    assert controller.tick() == []


@pytest.mark.parametrize(
    ("cancel_error", "expected"),
    [
        ("cards: cancelled", ()),
        ("cards: cancelled; process 123 survived TERM", ("vale: cards: cancelled; process 123 survived TERM",)),
    ],
)
def test_finish_stop_reports_only_material_cancellation_failures(make_controller, cancel_error, expected):
    cfg = _cluster("vale")
    started = Event()

    def probe(cfg, scope, *, previous, cancel_event):
        started.set()
        cancel_event.wait(1)
        row = _row(cfg, reachable=False, error="cancelled")
        row.section_status = {JOBS: SectionStatus(last_attempt_at=datetime.now(), error=cancel_error)}
        return row

    controller = make_controller([cfg], probe=probe, persist=lambda _snap: None)
    controller.tick()
    assert started.wait(1)
    controller.stop()

    assert controller.finish_stop(timeout=1.5) == expected
    assert controller.shutdown_errors == expected


def test_interval_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        WatchController([], interval=0)
    with pytest.raises(ValueError, match="finite"):
        WatchController([], interval=float("inf"))


def test_a_claim_another_process_wrote_to_the_cache_holds_the_next_automatic_probe(
    make_controller, tmp_path, monkeypatch, fixture_dir, probe_text
):
    """The default probe is the gated one: a section another process attempted a moment ago is not
    attempted again, and the next automatic probe is counted from that attempt."""
    monkeypatch.setenv(cache.STATE_ENV, str(tmp_path / "state"))
    routes = {
        ("vale", "queue"): "queue/vale_queue.txt",
        ("vale", "nodes"): "nodes/vale_sinfo.txt",
        ("vale", "budget"): "budget/vale_probe.txt",
    }
    fleet = FakeFleet(probe_text, routes)
    monkeypatch.setattr(ssh, "run", lambda alias, command, *, timeout=25.0, cancel_event=None: fleet.run(alias, command))
    cfg = {c.name: c for c in config.load_clusters(fixture_dir)}["vale"]
    clock = FakeClock()
    wall = _wall(clock)
    monkeypatch.setattr(refresh, "_utcnow", wall)

    # What another `hpc` leaves in the file the moment before it connects: the stamps, no data yet.
    stamps = {section: SectionStatus(last_attempt_at=wall(), attempt_seq=1) for section in (JOBS, NODES, BUDGET)}
    cache.write(FleetSnapshot(servers=[ServerSnapshot(name="vale", section_status=stamps)]))

    controller = make_controller([cfg], clock=clock, wall=wall)  # no `previous`: to the watch everything looks due
    controller.tick()
    _settle(controller)
    assert fleet.calls == []
    assert controller.next_due == 60  # counted from the other process's attempt, not from this tick

    clock.advance(60)
    controller.tick()
    _settle(controller)
    assert fleet.round_trips("vale") == 1 and fleet.count("vale", "budget") == 0  # the budget waits its 780 s
    assert controller.snapshot.servers[0].capacity.jobs_running == 5

    # The refresh key skips the schedule, not the floors: 10 s after the queue was read it is not
    # read again (30 s), while the budget, last asked 70 s ago, is past its own floor (20 s).
    clock.advance(10)
    controller.refresh()
    _settle(controller)
    assert (fleet.count("vale", "queue"), fleet.count("vale", "budget")) == (1, 1)
    assert controller.snapshot.servers[0].capacity.jobs_running == 5  # the held sections keep their data
    clock.advance(20)
    controller.refresh()
    _settle(controller)
    assert (fleet.count("vale", "queue"), fleet.count("vale", "budget")) == (2, 2)


def test_the_refresh_key_sends_no_login_to_a_server_whose_precheck_says_lapsed(
    make_controller, tmp_path, monkeypatch, fixture_dir, probe_text
):
    monkeypatch.setenv(cache.STATE_ENV, str(tmp_path / "state"))
    fleet = FakeFleet(probe_text, {("vega", "queue"): "queue/vale_queue.txt", ("vega", "budget"): "budget/vega_probe.txt"})
    monkeypatch.setattr(ssh, "run", lambda alias, command, *, timeout=25.0, cancel_event=None: fleet.run(alias, command))
    monkeypatch.setattr(ssh, "local_auth", lambda alias, **_kwargs: ssh.AUTH_LAPSED)
    cfg = {c.name: c for c in config.load_clusters(fixture_dir)}["vega"]
    clock = FakeClock()
    wall = _wall(clock)
    monkeypatch.setattr(refresh, "_utcnow", wall)

    controller = make_controller([cfg], clock=clock, wall=wall)
    controller.tick()
    _settle(controller)
    controller.refresh()
    _settle(controller)
    assert fleet.calls == []
    assert controller.snapshot.servers[0].error == cfg.auth_hint


def test_an_interval_under_a_servers_floor_is_raised_to_that_floor(make_controller):
    clock = FakeClock()
    vale, elm = _cluster("vale"), _cluster("elm", kind=Kind.BOX)
    calls: list[tuple[float, str]] = []

    def probe(cfg, scope, *, previous, cancel_event):
        calls.append((clock.now, cfg.name))
        return _row(cfg)

    controller = make_controller([vale, elm], interval=5, probe=probe, persist=lambda _snap: None, clock=clock)
    controller.tick()
    _settle(controller)
    for _ in range(6):
        clock.advance(5)
        controller.tick()
        _settle(controller)
    # Asked for every 5 s: a box is probed every 10 s and a cluster's login node every 30 s.
    assert [at for at, name in calls if name == "elm"] == [0, 10, 20, 30]
    assert [at for at, name in calls if name == "vale"] == [0, 30]

    note = cli._interval_note("--interval", 5, {"vale": 30.0, "meluxina": 30.0, "elm": 10.0})
    assert note == (
        "note: --interval 5 is shorter than the probe gate allows — effective interval: 10 s for elm; 30 s for vale, meluxina"
    )
    assert cli._interval_note("--interval", 60, {"vale": 60.0, "elm": 60.0}) is None
