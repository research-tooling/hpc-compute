"""The snapshot cache: partial merge, the offline guard, atomic writes, and the two age flags.

The behavior worth protecting here is what the cache must not do: it must not lose a row a run did
not ask about, must not overwrite a good file with a network outage, must not leave a half-written
document behind, and must never become a reason for the tool to fail. Every test below is one of
those four.
"""

import dataclasses
import fcntl
import json
import os
import stat
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from conftest import FakeFleet

from compute import cache, cli, collect, config, gate, refresh
from compute.model import (
    SCHEMA_VERSION,
    Alert,
    Budget,
    BudgetKind,
    Capacity,
    FleetSnapshot,
    Freshness,
    GpuCard,
    Kind,
    NodeRow,
    SectionStatus,
    ServerSnapshot,
    Severity,
    SlurmJob,
    epoch,
    freshness,
)
from compute.probes import ssh

NOW = datetime(2026, 8, 5, 12, 0, 0)

ROUTES = {
    ("vale", "queue"): "queue/vale_queue.txt",
    ("vale", "nodes"): "nodes/vale_sinfo.txt",
    ("vale", "budget"): "budget/vale_probe.txt",
    ("meluxina", "queue"): "queue/meluxina_queue.txt",
    ("meluxina", "budget"): "budget/meluxina_probe.txt",
    ("elm", "cards"): "gpu/elm_cards.txt",
    ("elm", "procs"): "gpu/elm_procs.txt",
    ("elm", "disk"): "disk/elm_df.txt",
}


@pytest.fixture
def cache_file(tmp_path, monkeypatch):
    """Point the whole cache at a scratch directory — the real one is never touched by a test."""
    monkeypatch.setenv(cache.STATE_ENV, str(tmp_path / "state"))
    return cache.cache_path()


@pytest.fixture
def clusters(fixture_dir):
    return {c.name: c for c in config.load_clusters(fixture_dir)}


@pytest.fixture
def fleet(monkeypatch, probe_text):
    f = FakeFleet(probe_text, ROUTES)
    monkeypatch.setattr(ssh, "run", f.run)
    return f


@pytest.fixture
def berlin():
    """A naive (schema-2) stamp is local time, so pin the zone whose 2026-10-25 change is under test."""
    before = os.environ.get("TZ")
    os.environ["TZ"] = "Europe/Berlin"
    time.tzset()
    yield
    if before is None:
        del os.environ["TZ"]
    else:
        os.environ["TZ"] = before
    time.tzset()


def _server(name, *, kind=Kind.SLURM, reachable=True, age_s=0, budget_age_s=None, used=1.0):
    stamp = NOW - timedelta(seconds=age_s)
    return ServerSnapshot(
        name=name,
        kind=kind,
        reachable=reachable,
        probed_at=stamp,
        budgets=[
            Budget(
                kind=BudgetKind.QUOTA,
                used=used,
                limit=140.0,
                frac=used / 140.0,
                probed_at=NOW - timedelta(seconds=budget_age_s if budget_age_s is not None else age_s),
            )
        ],
    )


def _snapshot(servers, scope=("budget", "gpus", "jobs", "nodes")):
    return FleetSnapshot(generated_at=NOW, scope=sorted(scope), servers=servers)


# --------------------------------------------------------------------------- location and reading
def test_the_cache_lives_under_xdg_state_home(tmp_path, monkeypatch):
    monkeypatch.setenv(cache.STATE_ENV, str(tmp_path))
    assert cache.cache_path() == tmp_path / "compute" / "last.json"
    monkeypatch.delenv(cache.STATE_ENV)
    assert cache.cache_path() == Path.home() / ".local" / "state" / "compute" / "last.json"


def test_a_new_state_directory_is_private_and_an_existing_one_is_left_alone(cache_file):
    old = os.umask(0o022)
    try:
        cache.write(_snapshot([_server("vale")]))
        assert stat.S_IMODE(cache_file.parent.stat().st_mode) == 0o700
        cache_file.parent.chmod(0o750)  # the user's own choice
        cache.write(_snapshot([_server("vale")]))
        assert stat.S_IMODE(cache_file.parent.stat().st_mode) == 0o750
    finally:
        os.umask(old)


def test_a_snapshot_survives_the_round_trip(cache_file):
    snap = _snapshot([_server("vale"), _server("elm", kind=Kind.BOX)])
    cache.write(snap, cache_file)
    assert cache.load_cache(cache_file).to_json() == snap.to_json()


def test_a_missing_or_corrupt_cache_reads_as_no_cache(cache_file, tmp_path):
    assert cache.load_cache(cache_file) is None  # never written

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text('{"schema_version": 1, "servers": [')  # truncated mid-write
    assert cache.load_cache(cache_file) is None

    cache_file.write_text("not json at all")
    assert cache.load_cache(cache_file) is None

    cache_file.write_text(json.dumps({"schema_version": 99, "servers": []}))
    assert cache.load_cache(cache_file) is None

    # A schema-1 file (one `budget` per server) reads as no cache, not as a crash.
    cache_file.write_text(json.dumps({"schema_version": 1, "servers": [{"name": "vale", "kind": "slurm"}]}))
    assert cache.load_cache(cache_file) is None

    cache_file.write_text(json.dumps({"schema_version": 2, "servers": [{"name": "vale", "kind": "banana"}]}))
    assert cache.load_cache(cache_file) is None


@pytest.mark.parametrize(
    "broken",
    [
        lambda doc: doc["servers"].append(None),
        lambda doc: doc["servers"].append("vale"),
        lambda doc: doc["servers"][0].update(budgets=None),  # what the budget history reads
        lambda doc: doc["servers"][0].update(jobs=None, alerts=None),
        lambda doc: doc["servers"][0].update(budgets=[None]),
        lambda doc: doc.update(servers={"vale": {}}),
    ],
)
def test_a_cache_whose_rows_are_not_server_rows_reads_as_no_cache(cache_file, broken):
    doc = _snapshot([_server("vale")]).to_json()
    broken(doc)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(doc))
    assert cache.load_cache(cache_file) is None


def test_a_schema_2_cache_with_naive_stamps_still_loads_and_the_next_write_upgrades_it(cache_file):
    doc = _snapshot([_server("vale", age_s=900)]).to_json()
    doc["schema_version"] = 2
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(doc))

    loaded = cache.load_cache(cache_file)
    assert loaded is not None and loaded.schema_version == 2
    assert loaded.servers[0].probed_at == NOW - timedelta(seconds=900)  # naive, exactly as written
    assert cache.age_s(loaded, now=NOW) == 900

    stamp = datetime.now(timezone.utc)
    live = dataclasses.replace(_server("vale", used=9.0), probed_at=stamp)
    assert cache.store(FleetSnapshot(generated_at=stamp, scope=["budget"], servers=[live]), path=cache_file) is True
    after = cache.load_cache(cache_file)
    assert after.schema_version == SCHEMA_VERSION == 3
    assert after.servers[0].probed_at == stamp and after.servers[0].budgets[0].used == 9.0


def test_fresh_data_wins_a_merge_across_the_autumn_clock_change(berlin):
    """A legacy row stamped 02:50 local, then a probe 30 minutes later that the wall clock calls 02:20.
    Compared as naive local times the fresh row would look older; compared as instants it is newer and wins."""
    legacy = datetime(2026, 10, 25, 2, 50)  # first pass through the repeated hour: 00:50 UTC
    fresh = datetime(2026, 10, 25, 1, 20, tzinfo=timezone.utc)  # 02:20 CET
    assert fresh.astimezone().replace(tzinfo=None) < legacy and epoch(fresh) - epoch(legacy) == 1800

    was = dataclasses.replace(_server("vale", used=1.0), probed_at=legacy)
    was.section_status = {"budget": SectionStatus(last_attempt_at=legacy, last_success_at=legacy)}
    now = dataclasses.replace(_server("vale", used=9.0), probed_at=fresh)
    now.section_status = {"budget": SectionStatus(last_attempt_at=fresh, last_success_at=fresh)}
    previous = FleetSnapshot(generated_at=legacy, scope=["budget"], servers=[was])
    merged = cache.merge(previous, FleetSnapshot(generated_at=fresh, scope=["budget"], servers=[now]))

    row = merged.servers[0]
    assert row.probed_at == fresh and row.budgets[0].used == 9.0
    assert row.section_status["budget"].last_success_at == fresh and merged.generated_at == fresh


# --------------------------------------------------------------------------- partial-scope merge
def test_a_partial_run_leaves_the_servers_it_did_not_probe_exactly_as_they_were(cache_file):
    """`hpc gpus` probes the boxes. The clusters in the file must come back out of it byte for
    byte — `probed_at` above all, because that is what the view labels their age with."""
    before = _snapshot([_server("vale", age_s=900), _server("meluxina", age_s=900), _server("elm", kind=Kind.BOX, age_s=900)])
    cache.write(before, cache_file)

    gpus_run = _snapshot([_server("elm", kind=Kind.BOX, age_s=0, used=9.0)], scope=("gpus",))
    assert cache.store(gpus_run, path=cache_file) is True

    after = {s.name: s for s in cache.load_cache(cache_file).servers}
    assert after["vale"].to_json() == before.servers[0].to_json()
    assert after["meluxina"].to_json() == before.servers[1].to_json()
    assert after["elm"].probed_at == NOW
    # ... and within the row it did probe, the sections it did not ask for are kept too: `gpus` says
    # nothing about disk, so the box's budget is the one from the earlier run.
    assert after["elm"].budgets[0].used == 1.0
    assert sorted(after) == ["elm", "meluxina", "vale"]


def test_a_budget_only_run_does_not_delete_the_queue_from_the_cache(cli_env, fleet, capsys):
    """`hpc budget` asks every server about its budget and nothing else. Row-level replacement
    would then wipe the jobs, the nodes and the cards out of the cache for the whole fleet."""
    cli.main(["--color", "never"])
    full = {s.name: s for s in cache.load_cache(cli_env).servers}
    assert full["vale"].jobs and full["vale"].nodes and full["elm"].gpus

    cli.main(["budget", "--color", "never"])
    capsys.readouterr()
    after = {s.name: s for s in cache.load_cache(cli_env).servers}
    assert [j.job_id for j in after["vale"].jobs] == [j.job_id for j in full["vale"].jobs]
    assert after["vale"].capacity.gpus_total == full["vale"].capacity.gpus_total
    assert len(after["elm"].gpus) == len(full["elm"].gpus)


def test_the_merged_file_keeps_the_fleet_reading_order(cache_file):
    """Clusters first, then boxes, each alphabetical — the order the default view uses, so a
    `--cached` render after a partial run is not shuffled."""
    cache.write(_snapshot([_server("oak", kind=Kind.BOX), _server("vale")]), cache_file)
    cache.store(_snapshot([_server("elm", kind=Kind.BOX), _server("meluxina")]), path=cache_file)
    assert [s.name for s in cache.load_cache(cache_file).servers] == ["meluxina", "vale", "elm", "oak"]


def test_a_server_probed_and_unreachable_this_run_is_still_updated(cache_file):
    """Freshly down is new information. As long as the run reached something, it is recorded."""
    cache.write(_snapshot([_server("vale"), _server("meluxina")]), cache_file)
    now_down = _snapshot([_server("vale", reachable=False, age_s=0), _server("meluxina", age_s=0)])
    assert cache.store(now_down, path=cache_file) is True
    stored = {s.name: s for s in cache.load_cache(cache_file).servers}
    assert stored["vale"].reachable is False


def test_store_merges_into_the_file_on_disk_and_keeps_its_newer_section(cache_file):
    newer = _server("vale")
    newer.jobs = [SlurmJob("new")]
    newer.section_status = {"jobs": SectionStatus(NOW, NOW)}
    cache.write(_snapshot([newer], scope=("jobs",)), cache_file)

    old_time = NOW - timedelta(minutes=2)
    late = _server("vale", age_s=120)
    late.jobs = [SlurmJob("late")]
    late.section_status = {"jobs": SectionStatus(old_time, old_time)}

    assert cache.store(_snapshot([late], scope=("jobs",)), path=cache_file)
    stored = cache.load_cache(cache_file).servers[0]
    assert [job.job_id for job in stored.jobs] == ["new"]
    assert stored.section_status["jobs"] == SectionStatus(NOW, NOW)


# --------------------------------------------------------------------------- the offline guard
def test_a_run_that_reached_nothing_does_not_overwrite_a_run_that_did(cache_file):
    good = _snapshot([_server("vale"), _server("meluxina"), _server("elm", kind=Kind.BOX)])
    cache.write(good, cache_file)
    before = cache_file.read_bytes()

    outage = _snapshot([_server(n, reachable=False) for n in ("vale", "meluxina", "elm")])
    assert cache.store(outage, path=cache_file) is False
    assert cache_file.read_bytes() == before  # not rewritten, not even re-serialized


def test_the_guard_does_not_stand_in_the_way_of_a_first_ever_run(cache_file):
    """Nothing to protect: an all-unreachable first run is still worth recording."""
    assert cache.store(_snapshot([_server("vale", reachable=False)]), path=cache_file) is True
    assert cache.load_cache(cache_file) is not None


def test_the_guard_lets_a_recovery_through(cache_file):
    cache.write(_snapshot([_server("vale", reachable=False)]), cache_file)
    assert cache.store(_snapshot([_server("vale", reachable=True)]), path=cache_file) is True
    assert cache.load_cache(cache_file).servers[0].reachable is True


def test_the_guard_still_records_that_the_run_tried(cache_file):
    """The guard keeps the data but records the attempt, so the gate can count it."""
    earlier = NOW - timedelta(minutes=5)
    good = _server("vale", age_s=300, used=7.0)
    good.jobs = [SlurmJob("kept")]
    good.section_status = {"jobs": SectionStatus(earlier, earlier), "budget": SectionStatus(earlier, earlier)}
    cache.write(_snapshot([good]), cache_file)

    down = _server("vale", reachable=False, used=0.0)
    down.section_status = {"jobs": SectionStatus(NOW, None, "ssh: connection timed out")}
    assert cache.store(_snapshot([down], scope=("jobs",)), path=cache_file) is False

    row = cache.load_cache(cache_file).servers[0]
    assert row.section_status["jobs"] == SectionStatus(NOW, earlier, "ssh: connection timed out")
    assert row.section_status["budget"] == SectionStatus(earlier, earlier)  # not in the run's scope
    assert row.reachable is True and row.probed_at == earlier
    assert [j.job_id for j in row.jobs] == ["kept"] and row.budgets[0].used == 7.0


def test_a_server_out_of_service_is_stored_whatever_the_guard_decides(cache_file):
    """Its row is answered from the cluster file, so it says nothing about the network: stored when it
    is the only server of the run, and beside an outage that the guard holds back."""
    cache.write(_snapshot([_server("vale"), _server("meluxina")]), cache_file)
    gone = _server("meluxina", reachable=False, used=0.0)
    gone.status, gone.error = "access_expired", "project ended"
    assert cache.store(_snapshot([gone]), path=cache_file) is True
    stored = {s.name: s for s in cache.load_cache(cache_file).servers}
    assert stored["meluxina"].status == "access_expired" and stored["meluxina"].budgets[0].used == 0.0

    cache.write(_snapshot([_server("vale"), _server("meluxina")]), cache_file)
    down = _server("vale", reachable=False, used=5.0)
    assert cache.store(_snapshot([down, gone]), path=cache_file) is False
    stored = {s.name: s for s in cache.load_cache(cache_file).servers}
    assert stored["meluxina"].status == "access_expired"
    assert stored["vale"].reachable is True and stored["vale"].budgets[0].used == 1.0  # held back


# --------------------------------------------------------------------------- the claim
def test_a_claim_reads_its_clock_while_it_holds_the_cache_lock(cache_file, clusters):
    """Read before the lock, the later of two simultaneous runs can carry the earlier instant and see
    the other's stamp in its future — which the gate grants as a stepped clock, so both would probe."""
    held = []

    def clock():
        with cache_file.with_name(f"{cache_file.name}.lock").open("a+") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(True)
        return NOW

    def decide(cfg, row, now):
        return gate.decide(cfg, row, collect.ALL_SECTIONS, now, gate.Policy.general())

    _, _, stamp = cache.claim([clusters["vale"]], collect.ALL_SECTIONS, decide, clock=clock, path=cache_file)
    assert held == [True] and stamp == NOW


def test_the_second_of_two_overlapping_claims_is_granted_nothing(cache_file, clusters):
    cfgs = [clusters["vale"], clusters["elm"]]
    earlier = NOW - timedelta(minutes=30)
    vale = _server("vale", age_s=1800)
    vale.section_status = {name: SectionStatus(earlier, earlier, "exit 7") for name in ("jobs", "nodes", "budget")}
    cache.write(_snapshot([vale]), cache_file)  # elm has no row yet

    def decide(cfg, row, now):
        return gate.decide(cfg, row, collect.ALL_SECTIONS, now, gate.Policy.general())

    before, first, stamp = cache.claim(cfgs, collect.ALL_SECTIONS, decide, now=NOW, path=cache_file)
    _, second, _ = cache.claim(cfgs, collect.ALL_SECTIONS, decide, now=NOW, path=cache_file)
    assert stamp == NOW
    assert first["vale"].probe == {"jobs", "nodes", "budget"} and first["elm"].probe == {"jobs", "gpus", "budget"}
    assert second["vale"].probe == set() and second["elm"].probe == set()
    assert before.servers[0].section_status["jobs"].last_attempt_at == earlier  # the snapshot from before the stamps

    # The stamp is all a claim writes: the last success, the error and the data stay as they were.
    row = {s.name: s for s in cache.load_cache(cache_file).servers}["vale"]
    assert row.section_status["jobs"] == SectionStatus(NOW, earlier, "exit 7")
    assert row.probed_at == earlier and row.budgets[0].used == 1.0

    # And it does not stand in the way of the result it was made for, stamped with the same instant.
    result = dataclasses.replace(_server("vale", used=9.0), probed_at=NOW)
    result.section_status = {name: SectionStatus(NOW, NOW) for name in ("jobs", "nodes", "budget")}
    assert cache.store(_snapshot([result]), path=cache_file) is True
    stored = {s.name: s for s in cache.load_cache(cache_file).servers}["vale"]
    assert stored.budgets[0].used == 9.0 and stored.section_status["jobs"] == SectionStatus(NOW, NOW)


def test_a_claim_numbers_its_attempts_and_a_cache_from_before_the_failure_fields_still_loads(cache_file, clusters):
    vale = _server("vale", age_s=1800)
    vale.section_status = {name: SectionStatus(vale.probed_at, vale.probed_at) for name in ("jobs", "nodes", "budget")}
    doc = _snapshot([vale]).to_json()
    del doc["servers"][0]["link"]
    for status in doc["servers"][0]["section_status"].values():
        del status["failures"], status["failure_kind"], status["attempt_seq"]
    cache_file.parent.mkdir(parents=True)
    cache_file.write_text(json.dumps(doc))
    old = cache.load_cache(cache_file).servers[0].section_status["jobs"]
    assert (old.failures, old.failure_kind, old.attempt_seq) == (0, None, 0)
    assert cache.load_cache(cache_file).servers[0].link is None

    def decide(cfg, row, now):
        return gate.decide(cfg, row, collect.ALL_SECTIONS, now, gate.Policy.general())

    _, first, _ = cache.claim([clusters["vale"]], collect.ALL_SECTIONS, decide, now=NOW, path=cache_file)
    _, second, _ = cache.claim(
        [clusters["vale"]], collect.ALL_SECTIONS, decide, now=NOW + timedelta(seconds=61), path=cache_file
    )
    assert first["vale"].seq == {"jobs": 1, "nodes": 1, "budget": 1}
    assert second["vale"].seq == {"jobs": 2, "nodes": 2}  # the budget is inside its 780 s: not granted, not counted
    statuses = cache.load_cache(cache_file).servers[0].section_status
    assert (statuses["jobs"].attempt_seq, statuses["budget"].attempt_seq) == (2, 1)


# --------------------------------------------------------------------------- atomicity
def test_a_successful_write_leaves_no_temporary_file_behind(cache_file):
    cache.write(_snapshot([_server("vale")]), cache_file)
    assert [p.name for p in cache_file.parent.iterdir()] == ["last.json"]


def test_a_failed_write_leaves_the_previous_document_intact(cache_file, monkeypatch):
    cache.write(_snapshot([_server("vale")]), cache_file)
    before = cache_file.read_bytes()

    def explode(*a, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(json, "dump", explode)
    with pytest.raises(OSError, match="disk full"):
        cache.write(_snapshot([_server("meluxina")]), cache_file)

    assert cache_file.read_bytes() == before
    assert [p.name for p in cache_file.parent.iterdir()] == ["last.json"]  # the tmp file is gone


# --------------------------------------------------------------------------- age arithmetic
def _granted(cfg, row, max_age_s, scope=("jobs",)):
    """What ``--max-age`` lets through the probe gate for one server."""
    return gate.decide(cfg, row, scope, NOW, gate.Policy.max_age(max_age_s)).probe


def _attempted(name, age_s):
    stamp = NOW - timedelta(seconds=age_s)
    server = _server(name, age_s=age_s)
    server.section_status = {"jobs": SectionStatus(last_attempt_at=stamp, last_success_at=stamp)}
    return server


def test_max_age_holds_a_server_only_while_it_is_young_enough(clusters):
    vale, meluxina = _attempted("vale", 10), _attempted("meluxina", 600)
    assert _granted(clusters["vale"], vale, 60) == set()
    assert _granted(clusters["meluxina"], meluxina, 60) == {"jobs"}  # decided per server, not for the fleet
    assert _granted(clusters["meluxina"], meluxina, 3600) == set()
    # A server the cache has never seen is never fresh, so a newly added server is always probed (a
    # workstation's processes and cards together: one probe fills both).
    assert _granted(clusters["elm"], None, 3600) == {"jobs", "gpus"}


def test_max_age_counts_from_the_last_attempt_and_treats_legacy_as_unknown(clusters):
    server = _server("vale", age_s=10)
    server.section_status = {
        "jobs": SectionStatus(last_attempt_at=NOW - timedelta(seconds=10), last_success_at=NOW - timedelta(seconds=10)),
        "budget": SectionStatus(last_attempt_at=NOW - timedelta(seconds=90), last_success_at=NOW - timedelta(seconds=90)),
    }
    assert _granted(clusters["vale"], server, 60, {"jobs"}) == set()
    assert _granted(clusters["vale"], server, 60, {"budget"}) == {"budget"}
    # The attempt is what is counted, failed or not, so a server with lapsed auth is not probed on
    # every call.
    server.section_status["jobs"].error = "latest attempt failed"
    assert _granted(clusters["vale"], server, 60, {"jobs"}) == set()
    server.section_status = None
    assert _granted(clusters["vale"], server, 60, {"jobs"}) == {"jobs"}


def test_max_age_skips_nodes_when_the_server_did_not_opt_in(clusters):
    server = _server("sparse", age_s=10)
    server.node_partitions = None
    server.section_status = {
        "jobs": SectionStatus(last_attempt_at=NOW, last_success_at=NOW),
        "budget": SectionStatus(last_attempt_at=NOW, last_success_at=NOW),
    }
    decision = gate.decide(clusters["sparse"], server, {"jobs", "nodes", "budget"}, NOW, gate.Policy.max_age(60))
    assert decision.probe == set() and set(decision.held) == {"jobs", "budget"}  # nodes is neither: not asked for


def test_older_concurrent_result_cannot_replace_newer_section_or_row_state():
    old_time = NOW - timedelta(minutes=2)
    previous = ServerSnapshot(
        name="vale",
        reachable=True,
        probed_at=NOW,
        jobs=[SlurmJob("new")],
        capacity=Capacity(jobs_running=2, jobs_pending=1),
        section_status={"jobs": SectionStatus(NOW, NOW)},
    )
    late = ServerSnapshot(
        name="vale",
        reachable=False,
        probed_at=old_time,
        error="old failure",
        jobs=[SlurmJob("old")],
        capacity=Capacity(jobs_running=9, jobs_pending=9),
        section_status={"jobs": SectionStatus(old_time, old_time)},
    )
    merged = cache.merge_server(previous, late, {"jobs"})
    assert [job.job_id for job in merged.jobs] == ["new"]
    assert (merged.capacity.jobs_running, merged.capacity.jobs_pending) == (2, 1)
    assert merged.probed_at == NOW and merged.reachable is True and merged.error is None
    assert merged.section_status["jobs"] == previous.section_status["jobs"]

    fleet = cache.merge(_snapshot([previous]), FleetSnapshot(generated_at=old_time, scope=["jobs"], servers=[late]))
    assert fleet.generated_at == NOW

    legacy_late = dataclasses.replace(late, section_status=None)
    legacy_merged = cache.merge_server(previous, legacy_late, {"jobs"})
    assert [job.job_id for job in legacy_merged.jobs] == ["new"]
    assert (legacy_merged.capacity.jobs_running, legacy_merged.capacity.jobs_pending) == (2, 1)
    assert legacy_merged.section_status["jobs"] == previous.section_status["jobs"]


def test_newer_failed_attempt_preserves_newest_success_and_payload():
    success_time = NOW - timedelta(minutes=1)
    stale_success = NOW - timedelta(minutes=3)
    attempt_time = NOW
    previous = ServerSnapshot(
        name="vale",
        reachable=True,
        probed_at=success_time,
        jobs=[SlurmJob("good")],
        capacity=Capacity(jobs_running=1, jobs_pending=0),
        section_status={"jobs": SectionStatus(success_time, success_time)},
    )
    failed = ServerSnapshot(
        name="vale",
        reachable=True,
        probed_at=attempt_time,
        jobs=[SlurmJob("partial")],
        capacity=Capacity(jobs_running=8, jobs_pending=8),
        section_status={"jobs": SectionStatus(attempt_time, stale_success, "exit 7")},
    )
    merged = cache.merge_server(previous, failed, {"jobs"})
    assert [job.job_id for job in merged.jobs] == ["good"]
    assert (merged.capacity.jobs_running, merged.capacity.jobs_pending) == (1, 0)
    assert merged.section_status["jobs"] == SectionStatus(attempt_time, success_time, "exit 7")


def test_older_box_jobs_result_cannot_replace_newer_gpu_data():
    jobs_time = NOW - timedelta(minutes=2)
    gpu_time = NOW - timedelta(minutes=1)
    previous = ServerSnapshot(
        name="elm",
        kind=Kind.BOX,
        reachable=True,
        probed_at=gpu_time,
        capacity=Capacity(gpus_total=2, gpus_free=2, jobs_running=0, jobs_pending=0),
        section_status={
            "jobs": SectionStatus(jobs_time, jobs_time),
            "gpus": SectionStatus(gpu_time, gpu_time),
        },
    )
    late_jobs = ServerSnapshot(
        name="elm",
        kind=Kind.BOX,
        reachable=True,
        probed_at=jobs_time,
        capacity=Capacity(gpus_total=9, gpus_free=0, jobs_running=9, jobs_pending=0),
        section_status={"jobs": SectionStatus(jobs_time, jobs_time)},
    )
    merged = cache.merge_server(previous, late_jobs, {"jobs"})
    assert (merged.capacity.gpus_total, merged.capacity.gpus_free) == (2, 2)
    assert (merged.capacity.jobs_running, merged.capacity.jobs_pending) == (0, 0)


def test_the_cards_of_the_later_box_claim_win_a_merge_whatever_its_clock_says():
    def box(stamp, seq, used_mib):
        return ServerSnapshot(
            name="elm",
            kind=Kind.BOX,
            reachable=True,
            probed_at=stamp,
            gpus=[GpuCard(index=0, mem_used_mib=used_mib, mem_total_mib=80000)],
            capacity=Capacity(gpus_total=1, gpus_free=1 if used_mib == 0 else 0),
            section_status={s: SectionStatus(stamp, stamp, attempt_seq=seq) for s in ("jobs", "gpus")},
        )

    previous = box(NOW, 5, used_mib=0)
    merged = cache.merge_server(previous, box(NOW - timedelta(seconds=30), 6, used_mib=70000), {"jobs", "gpus"})
    assert merged.section_status["gpus"].attempt_seq == 6
    assert merged.gpus[0].mem_used_mib == 70000 and merged.capacity.gpus_free == 0
    stale = cache.merge_server(previous, box(NOW + timedelta(seconds=30), 4, used_mib=70000), {"jobs", "gpus"})
    assert stale.gpus[0].mem_used_mib == 0 and stale.section_status["gpus"].attempt_seq == 5


def test_the_result_of_the_later_claim_wins_a_merge_whatever_its_clock_says():
    """``attempt_seq`` is given out under the cache lock, so it orders two results for a section even
    when the slow one comes from a clock that was set back an hour in between."""
    earlier, later = NOW - timedelta(hours=1), NOW + timedelta(hours=1)
    previous = ServerSnapshot(
        name="vale",
        reachable=True,
        probed_at=NOW,
        jobs=[SlurmJob("first")],
        section_status={"jobs": SectionStatus(NOW, NOW, attempt_seq=4)},
    )
    slow = ServerSnapshot(
        name="vale",
        reachable=True,
        probed_at=earlier,
        jobs=[SlurmJob("second")],
        section_status={"jobs": SectionStatus(earlier, earlier, attempt_seq=5)},
    )
    merged = cache.merge_server(previous, slow, {"jobs"})
    assert [job.job_id for job in merged.jobs] == ["second"] and merged.probed_at == earlier
    assert merged.section_status["jobs"].attempt_seq == 5 and merged.section_status["jobs"].last_success_at == earlier

    stale = dataclasses.replace(slow, probed_at=later, section_status={"jobs": SectionStatus(later, later, attempt_seq=3)})
    kept = cache.merge_server(previous, stale, {"jobs"})
    assert [job.job_id for job in kept.jobs] == ["first"] and kept.section_status["jobs"].attempt_seq == 4

    # Without a number on both sides the timestamps decide, as they did before the field existed.
    unnumbered = dataclasses.replace(slow, section_status={"jobs": SectionStatus(earlier, earlier)})
    assert [job.job_id for job in cache.merge_server(previous, unnumbered, {"jobs"}).jobs] == ["first"]


def test_a_part_no_section_of_the_server_fills_any_more_is_dropped_with_its_counters_and_status():
    earlier = NOW - timedelta(minutes=5)
    with_nodes = ServerSnapshot(
        name="vale",
        reachable=True,
        probed_at=earlier,
        node_partitions=[],
        nodes=[NodeRow("n1", gpus_total=8, gpus_used=6)],
        capacity=Capacity(gpus_total=8, gpus_free=2, nodes_total=1, nodes_idle=0, jobs_running=1),
        section_status={"jobs": SectionStatus(earlier, earlier), "nodes": SectionStatus(earlier, earlier)},
    )
    # `node_overview:` was removed from the cluster file; the next run asks for the queue.
    without = ServerSnapshot(
        name="vale",
        reachable=True,
        probed_at=NOW,
        capacity=Capacity(jobs_running=3),
        section_status={"jobs": SectionStatus(NOW, NOW)},
    )
    merged = cache.merge_server(with_nodes, without, {"jobs", "budget"})
    assert merged.nodes == [] and merged.capacity.jobs_running == 3
    assert (merged.capacity.gpus_total, merged.capacity.gpus_free, merged.capacity.nodes_total) == (None, None, None)
    assert set(merged.section_status) == {"jobs"}

    box = ServerSnapshot(
        name="elm",
        kind=Kind.BOX,
        reachable=True,
        probed_at=earlier,
        gpus=[GpuCard(index=0, mem_used_mib=0, mem_total_mib=80000)],
        capacity=Capacity(gpus_total=1, gpus_free=1, jobs_running=0),
        section_status={"jobs": SectionStatus(earlier, earlier), "gpus": SectionStatus(earlier, earlier)},
    )
    # The box became a SLURM cluster; the next run asks for the budget only.
    cluster = ServerSnapshot(name="elm", reachable=True, probed_at=NOW, section_status={"budget": SectionStatus(NOW, NOW)})
    merged = cache.merge_server(box, cluster, {"budget"})
    assert merged.gpus == [] and (merged.capacity.gpus_total, merged.capacity.gpus_free) == (None, None)
    assert set(merged.section_status) == {"jobs", "budget"}  # the queue's status stays until the queue is asked


def test_the_first_result_of_a_new_server_keeps_the_claims_of_sections_it_does_not_own(cache_file):
    claimed = ServerSnapshot(
        name="meluxina",
        section_status={"jobs": SectionStatus(NOW, attempt_seq=1), "budget": SectionStatus(NOW, attempt_seq=1)},
    )
    cache.write(_snapshot([claimed, _server("vale")]), cache_file)  # two runs have claimed; vale answered before
    first = _server("meluxina")
    first.jobs = [SlurmJob("1")]
    first.section_status = {"jobs": SectionStatus(NOW, NOW, attempt_seq=1)}
    assert cache.store(_snapshot([first], scope=("jobs",)), path=cache_file)
    row = {s.name: s for s in cache.load_cache(cache_file).servers}["meluxina"]
    assert [j.job_id for j in row.jobs] == ["1"] and row.section_status["jobs"].last_success_at == NOW
    assert row.section_status["budget"] == SectionStatus(NOW) and row.section_status["budget"].attempt_seq == 1

    cache.write(_snapshot([claimed, _server("vale")]), cache_file)
    down = _server("meluxina", reachable=False)
    down.section_status = {"jobs": SectionStatus(NOW, None, "exit 255", attempt_seq=1)}
    assert cache.store(_snapshot([down], scope=("jobs",)), path=cache_file) is False  # the offline guard
    row = {s.name: s for s in cache.load_cache(cache_file).servers}["meluxina"]
    assert row.section_status["jobs"].error == "exit 255" and row.section_status["budget"].attempt_seq == 1


def test_a_row_merged_from_two_overlapping_runs_has_the_alerts_of_its_merged_data(
    cache_file, clusters, probe_text, monkeypatch
):
    """`hpc jobs` claims, `hpc budget` stores a grant at 93 % meanwhile, then `hpc jobs` stores."""
    high = "account=p1 used=130 limit=140 unit=node-h\naccount=p2 used=35 limit=140 unit=node-h\n"
    routes = {("meluxina", "queue"): "queue/meluxina_queue.txt", ("meluxina", "budget"): "budget/meluxina_probe.txt"}
    fake = FakeFleet(lambda rel: high if rel == "HIGH" else probe_text(rel), routes)
    monkeypatch.setattr(ssh, "run", fake.run)
    mel = clusters["meluxina"]
    start = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    refresh.run([mel], collect.ALL_SECTIONS, policy=gate.Policy.general(), now=start)

    def budget_run_meanwhile(_names):
        routes[("meluxina", "budget")] = "HIGH"
        budget = gate.Policy.explicit({collect.BUDGET})
        refresh.run([mel], {collect.BUDGET}, policy=budget, now=start + timedelta(days=1, seconds=1))

    jobs = gate.Policy.explicit({collect.JOBS})
    refresh.run([mel], {collect.JOBS}, policy=jobs, now=start + timedelta(days=1), on_start=budget_run_meanwhile)
    row = cache.load_cache(cache_file).servers[0]
    assert [b.used for b in row.budgets] == [130.0, 35.0] and fake.count("meluxina", "queue") == 2
    assert [a.code for a in row.alerts] == ["budget_high"] and row.severity is Severity.WARN


def _overlap_rows(*, a_reachable: bool):
    """Run A (queue and budget, claimed at T0) and run B (budget only, claimed 21 s later). B answered
    and stored first; A's budget call failed. Returns ``(stored row after B, A's result)``."""
    t0 = NOW
    t_b = NOW + timedelta(seconds=21)
    earlier = NOW - timedelta(minutes=20)
    stored = _server("meluxina", used=20.0)
    stored.probed_at = t_b
    stored.section_status = {
        "jobs": SectionStatus(earlier, earlier, attempt_seq=1),
        "budget": SectionStatus(t_b, t_b, attempt_seq=3),
    }
    a = _server("meluxina", reachable=a_reachable, used=0.0)
    a.probed_at = t0
    if a_reachable:
        a.jobs = [SlurmJob("a")]
        a.section_status = {
            "jobs": SectionStatus(t0, t0, attempt_seq=2),
            "budget": SectionStatus(t0, earlier, "timed out after 6s", attempt_seq=2),
        }
        a.alerts = [
            Alert("probe_error", Severity.WARN, "meluxina: budget data unreadable — timed out after 6s", "budget"),
            Alert("probe_error", Severity.WARN, "meluxina: an alert from a file without sections"),
        ]
    else:
        a.error = "timed out after 6s"
        a.section_status = {
            "jobs": SectionStatus(t0, earlier, "timed out after 6s", attempt_seq=2),
            "budget": SectionStatus(t0, t_b, "timed out after 6s", attempt_seq=2),
        }
        a.alerts = [Alert("unreachable", Severity.WARN, "meluxina: unreachable — timed out after 6s")]
    return stored, a


def test_a_probe_error_is_dropped_where_the_merge_keeps_the_other_runs_result_for_its_section():
    stored, a = _overlap_rows(a_reachable=True)
    merged = cache.merge_server(stored, a, {"jobs", "budget"})
    assert merged.budgets[0].used == 20.0 and merged.section_status["budget"].attempt_seq == 3
    assert [j.job_id for j in merged.jobs] == ["a"]
    # B's budget is what the row shows; A's error about it goes. An alert written without a section
    # (an older cache file) stays with its run.
    assert [a.message for a in merged.alerts] == ["meluxina: an alert from a file without sections"]

    # The other way round A's result for the budget wins, and so does its alert.
    a.section_status["budget"].attempt_seq = 4
    kept = cache.merge_server(stored, a, {"jobs", "budget"})
    assert [a.section for a in kept.alerts] == ["budget", None]


def test_a_merged_row_is_reachable_or_not_as_its_latest_attempt_found():
    """A's connection timed out at T0; B reached the server 21 s later and stored first. The row keeps
    A's newer queue status and says what B found about the connection, without A's alert."""
    stored, a = _overlap_rows(a_reachable=False)
    merged = cache.merge_server(stored, a, {"jobs", "budget"})
    assert merged.section_status["jobs"].attempt_seq == 2 and merged.section_status["budget"].attempt_seq == 3
    assert merged.reachable is True and merged.error is None and merged.alerts == []

    # Stored in the other order, B's result is the newer one throughout.
    b = dataclasses.replace(stored, section_status={"budget": stored.section_status["budget"]})
    merged = cache.merge_server(a, b, {"budget"})
    assert merged.reachable is True and merged.error is None
    assert [a.code for a in merged.alerts] == []

    # Without B, A's attempt is the latest and the row is unreachable, with A's alert.
    older = dataclasses.replace(stored, section_status={"jobs": stored.section_status["jobs"]})
    merged = cache.merge_server(older, a, {"jobs", "budget"})
    assert merged.reachable is False and merged.error == "timed out after 6s"
    assert [a.code for a in merged.alerts] == ["unreachable"]


def test_a_gpus_only_run_on_a_workstation_dates_its_job_counts_and_leaves_its_budget_unread(cache_file, clusters, fleet):
    """The processes that give RUN and PEND are probed with the cards, so their age is known; the budget
    was not asked, so the row has no reading of it rather than no probe for it."""
    stamp = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    outcome = refresh.run([clusters["elm"]], {"gpus"}, policy=gate.Policy.explicit({"gpus"}), now=stamp)
    assert outcome.probed == {"elm": {"gpus", "jobs"}} and fleet.round_trips("elm") == 1
    row = cache.load_cache(cache_file).servers[0]
    assert row.capacity.jobs_running is not None
    assert freshness(row, "jobs", stamp) == (Freshness.CURRENT, 0)
    assert freshness(row, "gpus", stamp) == (Freshness.CURRENT, 0)
    assert freshness(row, "budget", stamp) == (Freshness.NEVER, None)
    # A row from a file without section status still reads its empty budget as not configured.
    legacy = dataclasses.replace(row, section_status=None)
    assert freshness(legacy, "budget", stamp) == (Freshness.NOT_CONFIGURED, None)


def test_the_section_of_an_alert_survives_the_cache_file_and_an_older_file_reads_as_none(cache_file):
    row = _server("vale")
    row.alerts = [Alert("probe_error", Severity.WARN, "vale: budget data unreadable — x", "budget")]
    cache.write(_snapshot([row]), cache_file)
    assert cache.load_cache(cache_file).servers[0].alerts[0].section == "budget"

    doc = _snapshot([row]).to_json()
    del doc["servers"][0]["alerts"][0]["section"]
    cache_file.write_text(json.dumps(doc))
    assert cache.load_cache(cache_file).servers[0].alerts[0].section is None


def test_the_headline_age_is_the_freshest_row():
    """The rows behind it label themselves; the header answers "when did the user last look"."""
    snap = _snapshot([_server("vale", age_s=3600), _server("elm", kind=Kind.BOX, age_s=120)])
    assert cache.age_s(snap, now=NOW) == 120


def test_subset_narrows_to_the_servers_a_command_asked_for():
    snap = _snapshot([_server("vale"), _server("meluxina"), _server("elm", kind=Kind.BOX)])
    assert [s.name for s in cache.subset(snap, ["elm", "vale"]).servers] == ["elm", "vale"]
    assert cache.subset(snap, ["nope"]).servers == []


# --------------------------------------------------------------------------- budget_min_interval
def test_a_budget_younger_than_budget_min_interval_is_reused(fleet, clusters):
    """Meluxina's `myquota` starts refusing when it is called every few seconds, so a recent budget is reused."""
    first = collect.collect([clusters["meluxina"]], {collect.BUDGET})
    assert fleet.count("meluxina", "budget") == 1
    assert [b.used for b in first.servers[0].budgets] == [60, 35]  # both grants, from the one call

    second = collect.collect([clusters["meluxina"]], {collect.BUDGET}, previous=first)
    assert fleet.count("meluxina", "budget") == 1  # not asked a second time
    assert [b.used for b in second.servers[0].budgets] == [60, 35]  # the list is reused whole
    # It carries its own timestamp, so the row reports the age of the number it is showing.
    assert second.servers[0].budgets[0].probed_at == first.servers[0].budgets[0].probed_at
    assert second.servers[0].reachable is True  # nothing was asked, but the server did answer before
    assert [a.code for a in second.servers[0].alerts] == []


def test_a_budget_older_than_the_interval_is_probed_again(fleet, clusters):
    first = collect.collect([clusters["meluxina"]], {collect.BUDGET})
    aged = first.servers[0]
    aged.section_status[collect.BUDGET].last_attempt_at = datetime.now() - timedelta(
        seconds=clusters["meluxina"].budget_min_interval + 1
    )
    for b in aged.budgets:
        b.probed_at = datetime.now() - timedelta(seconds=clusters["meluxina"].budget_min_interval + 1)
    collect.collect([clusters["meluxina"]], {collect.BUDGET}, previous=first)
    assert fleet.count("meluxina", "budget") == 2


def test_the_rest_of_the_row_is_still_probed_live_while_the_budget_is_reused(fleet, clusters):
    first = collect.collect([clusters["meluxina"]])
    second = collect.collect([clusters["meluxina"]], previous=first)
    assert fleet.count("meluxina", "queue") == 2  # the queue is never cached
    assert fleet.count("meluxina", "budget") == 1
    assert second.servers[0].probed_at > second.servers[0].budgets[0].probed_at


def test_budget_min_interval_zero_turns_the_reuse_off(fleet, clusters):
    cfg = dataclasses.replace(clusters["meluxina"], budget_min_interval=0)
    first = collect.collect([cfg], {collect.BUDGET})
    collect.collect([cfg], {collect.BUDGET}, previous=first)
    assert fleet.count("meluxina", "budget") == 2


# --------------------------------------------------------------------------- through the CLI
@pytest.fixture
def cli_env(monkeypatch, fixture_dir, cache_file):
    monkeypatch.setenv(config.CONFIG_ENV, str(fixture_dir))
    return cache_file


def test_a_timeout_longer_than_the_server_deadline_takes_the_deadline_with_it(cli_env, fleet, monkeypatch, capsys):
    """Every server gets 40 s for all of its probes. ``--timeout 90`` raises that deadline instead of being cut to it."""
    asked: list[float] = []

    def run(alias, command, *, timeout=25.0, cancel_event=None):
        asked.append(timeout)
        return fleet.run(alias, command, timeout=timeout)

    monkeypatch.setattr(ssh, "run", run)
    assert cli.main(["budget", "vale", "--timeout", "90", "--color", "never"]) == 0
    assert len(asked) == 1 and collect.DEFAULT_DEADLINE_S < asked[0] <= 90
    assert cli._time_limits(cli.build_parser().parse_args(["info", "--timeout", "5"])) == {
        "timeout_s": 5,
        "deadline_s": collect.DEFAULT_DEADLINE_S,  # a shorter timeout leaves the deadline alone
    }
    capsys.readouterr()


def test_a_live_run_writes_the_cache_and_cached_reads_it_back(cli_env, fleet, capsys):
    assert cli.main(["--color", "never"]) == 0
    capsys.readouterr()
    assert cache.load_cache(cli_env) is not None
    round_trips = len(fleet.calls)

    assert cli.main(["--cached", "--color", "never"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("cached · ")
    assert len(fleet.calls) == round_trips  # not one ssh call
    assert "vale" in out and "elm" in out


def test_cached_without_a_cache_is_an_error_not_a_silent_probe(cli_env, fleet, capsys):
    assert cli.main(["--cached"]) == 1
    assert "no cached snapshot" in capsys.readouterr().err
    assert fleet.calls == []


def _advance_clock(monkeypatch, seconds):
    """Move the clock the probe gate reads; a real run would simply be that much later."""
    later = datetime.now(timezone.utc) + timedelta(seconds=seconds)
    monkeypatch.setattr(refresh, "_utcnow", lambda: later)


def test_a_partial_run_through_the_cli_keeps_the_other_rows(cli_env, fleet, capsys, monkeypatch):
    cli.main(["--color", "never"])
    was = {s.name: s.probed_at for s in cache.load_cache(cli_env).servers}

    _advance_clock(monkeypatch, 15)  # past the boxes' 10 s floor; inside it `hpc gpus` is a cache read
    cli.main(["gpus", "--color", "never"])
    now = {s.name: s.probed_at for s in cache.load_cache(cli_env).servers}
    capsys.readouterr()

    assert now["vale"] == was["vale"] and now["meluxina"] == was["meluxina"]
    assert now["elm"] > was["elm"]


def test_max_age_probes_only_once_the_cache_has_aged_out(cli_env, fleet, capsys, monkeypatch):
    cli.main(["vale", "--color", "never"])
    round_trips = len(fleet.calls)
    capsys.readouterr()

    assert cli.main(["vale", "--max-age", "3600", "--color", "never"]) == 0
    assert len(fleet.calls) == round_trips  # fresh enough: served from the cache
    assert capsys.readouterr().out.startswith("cached · ")

    assert cli.main(["vale", "--max-age", "0", "--color", "never"]) == 0
    assert len(fleet.calls) == round_trips  # inside the 30 s floor, which no flag gets under
    assert capsys.readouterr().out.startswith("cached · ")

    _advance_clock(monkeypatch, 31)
    assert cli.main(["vale", "--max-age", "0", "--color", "never"]) == 0
    assert len(fleet.calls) > round_trips  # stale: probed live
    assert not capsys.readouterr().out.startswith("cached · ")


def test_max_age_holds_even_while_a_server_is_failing(cli_env, fleet, capsys):
    """A section with an error does not make ``--max-age`` probe the fleet again: a server whose login
    lapses regularly always has one."""
    assert cli.main(["--max-age", "300", "--color", "never"]) == 0
    capsys.readouterr()
    round_trips = len(fleet.calls)
    stored = {s.name: s for s in cache.load_cache(cli_env).servers}
    assert round_trips >= len(stored) and stored["deucalion"].section_status["jobs"].error

    assert cli.main(["--max-age", "300", "--color", "never"]) == 0
    assert len(fleet.calls) == round_trips  # not one ssh call, to the failing server or any other
    assert capsys.readouterr().out.startswith("cached · ")


def test_a_second_run_inside_the_floor_renders_the_same_fleet_without_ssh(cli_env, fleet, capsys, monkeypatch):
    assert cli.main(["--color", "never"]) == 0
    first = capsys.readouterr().out
    round_trips = len(fleet.calls)

    assert cli.main(["--color", "never"]) == 0
    header, _, body = capsys.readouterr().out.partition("\n")
    assert len(fleet.calls) == round_trips
    assert header.startswith("cached · ") and body == first  # held is not failed: same rows, same totals

    # Fifteen seconds on, the boxes are due and the clusters are not: one run shows both kinds of row.
    _advance_clock(monkeypatch, 15)
    assert cli.main(["--color", "never"]) == 0
    assert {alias for alias, _ in fleet.calls[round_trips:]} == {"elm", "oak"}
    assert capsys.readouterr().out == first


def test_doctor_probe_twice_inside_the_budget_floor_asks_each_site_once(cli_env, fleet, capsys):
    """`doctor --probe` keeps to `budget_min_interval` and leaves a stamp, so the next run knows it has run."""
    cli.main(["doctor", "--probe", "--color", "never"])
    first = capsys.readouterr().out
    round_trips = len(fleet.calls)
    stored = {s.name: s for s in cache.load_cache(cli_env).servers}
    assert fleet.count("meluxina", "budget") == 1 and stored["meluxina"].section_status["budget"].last_attempt_at

    cli.main(["doctor", "--probe", "--color", "never"])
    assert len(fleet.calls) == round_trips
    assert capsys.readouterr().out == first  # the same grades, read back from what the first run stored


def _deny(fleet, monkeypatch, alias):
    """Make ``alias`` refuse the login, the way a lapsed certificate or a dead OTP master does."""

    def run(target, command, *, timeout=25.0, cancel_event=None):
        if target != alias:
            return fleet.run(target, command, timeout=timeout)
        fleet.calls.append((target, command))
        return ssh.ProbeResult(rc=255, stderr="user1@login.example.org: Permission denied (publickey).\n")

    monkeypatch.setattr(ssh, "run", run)


def test_a_denied_login_is_not_repeated_until_its_backoff_has_passed(cli_env, fleet, capsys, monkeypatch):
    """A login node's ban rule counts failed logins, so a pass does not send another one to a server
    that denied the last: 900 s, 1800 s, then 3600 s pass between them."""
    _deny(fleet, monkeypatch, "vega")

    def fleet_pass(at_s):
        _advance_clock(monkeypatch, at_s)
        mark = len(fleet.calls)
        assert cli.main(["--color", "never"]) == 0
        capsys.readouterr()
        asked = [alias for alias, _ in fleet.calls[mark:]]
        return asked.count("vega"), asked.count("vale")

    assert fleet_pass(0) == (1, 1)
    assert fleet_pass(61) == (0, 1)  # the others are probed as usual; vega is left alone
    row = {s.name: s for s in cache.load_cache(cli_env).servers}["vega"]
    assert row.error.startswith("2FA lapsed") and not row.reachable  # held, and still shown as what it is
    assert (row.link.failure_kind, row.link.failures) == ("auth", 1)
    assert fleet_pass(840) == (0, 1)
    assert fleet_pass(901) == (1, 1)  # second denial: 1800 s from here
    assert fleet_pass(901 + 1740) == (0, 1)
    assert fleet_pass(901 + 1801) == (1, 1)  # third: 3600 s, and it stays there
    assert fleet_pass(2702 + 3540) == (0, 1)
    assert fleet_pass(2702 + 3601) == (1, 1)
    assert {s.name: s for s in cache.load_cache(cli_env).servers}["vega"].link.failures == 4


def test_jobs_then_budget_on_a_denied_server_is_one_failed_login(cli_env, fleet, capsys, monkeypatch):
    """The denial is recorded for the server, not for the section that happened to be asked."""
    _deny(fleet, monkeypatch, "vega")
    cli.main(["jobs", "--color", "never"])
    cli.main(["budget", "--color", "never"])
    assert fleet.round_trips("vega") == 1
    assert fleet.count("vale", "budget") == 1  # the budget pass did run, for the servers that answer

    # Naming the server tells the tool the user may have just renewed the login: the backoff steps aside ...
    cli.main(["budget", "vega", "--color", "never"])
    assert fleet.round_trips("vega") == 2
    # ... and the floor does not.
    cli.main(["budget", "vega", "--color", "never"])
    capsys.readouterr()
    assert fleet.round_trips("vega") == 2


def test_a_site_whose_auth_has_lapsed_locally_is_not_connected_to_and_its_row_says_why(cli_env, fleet, capsys, monkeypatch):
    asked = []

    def local_auth(alias, **_kwargs):
        asked.append(alias)
        return "lapsed" if alias == "vega" else "unknown"

    monkeypatch.setattr(ssh, "local_auth", local_auth)
    assert cli.main(["-d", "--color", "never"]) == 0
    assert sorted(asked) == [
        "altiplano",
        "inn-musica",
        "lnz-musica",
        "vega",
        "vie-musica",
    ]  # only the sites with an `auth_hint`
    assert fleet.round_trips("vega") == 0 and fleet.round_trips("altiplano") == 1 and fleet.round_trips("vale") == 1
    assert "2FA lapsed — run `ssh vega` (OTP)" in capsys.readouterr().out

    row = {s.name: s for s in cache.load_cache(cli_env).servers}["vega"]
    assert row.error == "2FA lapsed — run `ssh vega` (OTP)" and not row.reachable
    # No login was sent, so there is no attempt to stamp and no failure to count.
    assert (row.link.failure_kind, row.link.failures, row.link.last_attempt_at) == ("auth", 0, None)
    assert row.section_status is None

    _advance_clock(monkeypatch, 3600)
    cli.main(["--color", "never"])
    assert fleet.round_trips("vega") == 0  # for as long as the precheck says so
    cli.main(["vega", "--color", "never"])  # naming it is the way past a precheck that is wrong
    capsys.readouterr()
    assert fleet.round_trips("vega") == 1


def test_a_renewed_certificate_releases_the_hold_of_one_denied_login(cli_env, fleet, capsys, monkeypatch):
    _deny(fleet, monkeypatch, "vega")
    answers = {"vega": "unknown"}
    monkeypatch.setattr(ssh, "local_auth", lambda alias, **_kwargs: answers.get(alias, "unknown"))

    def fleet_pass(at_s):
        _advance_clock(monkeypatch, at_s)
        cli.main(["--color", "never"])
        capsys.readouterr()
        return fleet.round_trips("vega")

    assert fleet_pass(0) == 1
    assert fleet_pass(61) == 1  # denied once: held for 900 s
    answers["vega"] = "valid"
    assert fleet_pass(122) == 2  # the precheck sees a usable login: no waiting, no flag
    # Denied again all the same, so the precheck is wrong about this server and stops releasing it.
    assert fleet_pass(183) == 2
    # A certificate written after that second denial is a new login: one more attempt, and only one.
    written = datetime.now(timezone.utc).timestamp() + 200
    monkeypatch.setattr(ssh, "local_auth_since", lambda alias, **_kwargs: written)
    assert fleet_pass(244) == 3
    assert fleet_pass(305) == 3


def test_cached_json_is_the_same_document_as_a_live_json_run(cli_env, fleet, capsys):
    cli.main(["--json"])
    live = json.loads(capsys.readouterr().out)
    cli.main(["--cached", "--json"])
    cached = json.loads(capsys.readouterr().out)
    assert cached == live


def test_a_cached_render_never_writes_the_cache(cli_env, fleet, capsys):
    cli.main(["--color", "never"])
    before = cli_env.read_bytes()
    cli.main(["--cached", "--color", "never"])
    capsys.readouterr()
    assert cli_env.read_bytes() == before


def test_hpc_html_from_the_cache_or_inside_every_floor_says_so_and_never_claims_a_fresh_reading(cli_env, fleet, capsys):
    page = cli_env.parent / "status.html"
    assert cli.main(["html", "-o", str(page)]) == 0
    assert "from the cache" not in capsys.readouterr().out and "from the cache" not in page.read_text()
    round_trips = len(fleet.calls)

    assert cli.main(["html", "-o", str(page)]) == 0  # the timer's tick right after a manual run: nobody is due
    assert "from the cache — the data is " in capsys.readouterr().out and len(fleet.calls) == round_trips
    assert "no server was due for a probe on this run — rendered from the cache" in page.read_text()

    assert cli.main(["html", "--cached", "-o", str(page)]) == 0
    text = page.read_text()
    assert "rendered from the cache (--cached): no server was asked" in text and "every server was unreachable" not in text
    assert "published by hpc html" in text and "compute-snapshot.timer" not in text


def test_unlisted_accounts_belong_to_the_budget_section(tmp_path):
    previous = _server("deucalion")
    previous.unlisted_accounts = ["new-acct3"]
    assert cache.merge_server(previous, _server("deucalion"), {"jobs"}).unlisted_accounts == ["new-acct3"]  # budget not asked
    assert cache.merge_server(previous, _server("deucalion"), {"budget"}).unlisted_accounts == []
    # A file from before the field reads back with an empty list, not with None.
    doc = _snapshot([previous]).to_json()
    del doc["servers"][0]["unlisted_accounts"]
    path = tmp_path / "last.json"
    path.write_text(json.dumps(doc))
    assert cache.load_cache(path).servers[0].unlisted_accounts == []
