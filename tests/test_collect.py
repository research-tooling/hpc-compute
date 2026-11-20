"""Collector tests: probe routing, the per-server deadline, and severity/alert derivation.

Every probe here is served from a recorded fixture through a fake ``ssh.run``. The autouse network
guard means a routing mistake that reaches for a real host fails the test instead of quietly
hitting the fleet.
"""

import dataclasses
import threading
from datetime import date, timedelta

import pytest
from conftest import FakeFleet, nonce_of, queue_nonce_of, terminate_queue

from compute import collect, config
from compute.model import BudgetKind, EtaKind, Kind, Severity
from compute.probes import slurm, ssh


@pytest.fixture
def fleet(monkeypatch, probe_text):
    """A fake fleet wired to the recorded fixtures for vale, meluxina, elm and oak."""
    f = FakeFleet(
        probe_text,
        {
            ("vale", "queue"): "queue/vale_queue.txt",
            ("vale", "nodes"): "nodes/vale_sinfo.txt",
            ("vale", "budget"): "budget/vale_probe.txt",
            ("meluxina", "queue"): "queue/meluxina_queue.txt",
            ("meluxina", "budget"): "budget/meluxina_probe.txt",
            ("elm", "cards"): "gpu/elm_cards.txt",
            ("elm", "procs"): "gpu/elm_procs.txt",
            ("elm", "disk"): "disk/elm_df.txt",
            ("oak", "cards"): "gpu/oak_cards.txt",
            ("oak", "procs"): "gpu/oak_procs.txt",
            ("oak", "disk"): "disk/synth_full_df.txt",
        },
    )
    monkeypatch.setattr(ssh, "run", f.run)
    return f


@pytest.fixture
def clusters(fixture_dir):
    return {c.name: c for c in config.load_clusters(fixture_dir)}


# --------------------------------------------------------------------------- SLURM
def test_slurm_server_gathers_queue_nodes_and_budget_in_one_pass(fleet, clusters):
    snap = collect.collect([clusters["vale"]])
    assert snap.scope == sorted(collect.ALL_SECTIONS)
    assert len(snap.servers) == 1

    s = snap.servers[0]
    assert s.reachable is True and s.kind is Kind.SLURM
    assert s.probe_ms is not None and s.probed_at is not None
    assert (s.capacity.jobs_running, s.capacity.jobs_pending) == (5, 1)
    assert (s.capacity.gpus_free, s.capacity.gpus_total) == (9, 28)
    assert (s.capacity.nodes_total, s.capacity.nodes_idle) == (5, 1)
    assert len(s.jobs) == 6 and len(s.nodes) == 5
    assert [b.kind for b in s.budgets] == [BudgetKind.FAIRSHARE, BudgetKind.FAIRSHARE]  # both vale lanes
    assert s.error is None


def test_node_data_is_probed_exactly_once_per_server(fleet, clusters):
    """The capacity cell and the node table need the same sinfo+squeue round-trip. Both read one parse,
    so it runs once."""
    collect.collect([clusters["vale"]])
    assert fleet.count("vale", "nodes") == 1
    assert fleet.count("vale", "queue") == 1
    # ... and all three probes rode in on one connection.
    assert fleet.round_trips("vale") == 1


def test_a_narrow_scope_costs_fewer_round_trips(fleet, clusters):
    collect.collect([clusters["vale"]], {collect.BUDGET})
    assert fleet.count("vale", "queue") == 0
    assert fleet.count("vale", "nodes") == 0
    assert fleet.count("vale", "budget") == 1


def test_a_cluster_with_no_node_overview_is_never_asked_for_nodes(fleet, clusters):
    snap = collect.collect([clusters["meluxina"]], {collect.NODES})
    assert fleet.count("meluxina", "nodes") == 0
    s = snap.servers[0]
    # Nothing was probed, so "unreachable" would be wrong, and no alert claims it.
    assert s.reachable is False
    assert "not probed" in (s.error or "")
    assert [a.code for a in s.alerts] == []


# --------------------------------------------------------------------------- boxes
def test_box_snapshot_joins_cards_processes_and_disk(fleet, clusters):
    snap = collect.collect([clusters["elm"]])
    s = snap.servers[0]
    assert s.kind is Kind.BOX and s.reachable is True
    assert len(s.gpus) == 2
    assert [len(c.procs) for c in s.gpus] == [5, 1]
    assert s.capacity.gpus_total == 2 and s.capacity.gpus_free == 1  # one card under the idle floor
    assert s.capacity.jobs_running == 0  # six processes, none of them the user's
    assert len(s.budgets) == 1
    assert s.budgets[0].kind is BudgetKind.DISK and s.budgets[0].frac == 0.46


def test_a_full_home_on_a_box_raises_disk_high(fleet, clusters):
    snap = collect.collect([clusters["oak"]])
    s = snap.servers[0]
    assert [a.code for a in s.alerts] == ["disk_high"]
    assert s.alerts[0].severity is Severity.WARN
    assert s.severity is Severity.WARN


def test_the_workstation_the_tool_runs_on_is_probed_locally_not_over_ssh(fleet, clusters, monkeypatch):
    """`hpc` running on oak reads oak through a local shell: ssh to itself needs keys the machine may
    not have, and would report the machine the tool runs on as unreachable."""
    monkeypatch.setattr(config, "local_hostnames", lambda: frozenset({"oak"}))
    fleet.routes.update({(None, kind): path for (alias, kind), path in list(fleet.routes.items()) if alias == "oak"})

    snap = collect.collect([clusters["oak"], clusters["elm"]])
    by_name = {s.name: s for s in snap.servers}

    here = by_name["oak"]
    assert here.reachable is True and here.local is True and here.ssh is None
    assert fleet.round_trips("oak") == 0  # every oak probe ran with alias None

    twin = by_name["elm"]
    assert twin.reachable is True and twin.local is False and twin.ssh == "elm"
    assert fleet.round_trips("elm") == 1  # the twin still goes over ssh


# --------------------------------------------------------------------------- failure handling
def test_one_timed_out_server_does_not_block_the_others(fleet, clusters):
    fleet.timeout_on.add("meluxina")
    snap = collect.collect([clusters["meluxina"], clusters["vale"]])
    by_name = {s.name: s for s in snap.servers}

    down = by_name["meluxina"]
    assert down.reachable is False
    assert "timed out" in (down.error or "")
    assert [a.code for a in down.alerts] == ["unreachable"]
    assert down.severity is Severity.WARN

    assert by_name["vale"].reachable is True
    assert by_name["vale"].capacity.jobs_running == 5


def test_an_unreachable_host_reports_the_ssh_error(monkeypatch, clusters):
    def refused(alias, command, *, timeout=25.0):
        return ssh.ProbeResult(rc=255, stderr="ssh: connect to host deucalion port 22: Connection refused\n")

    monkeypatch.setattr(ssh, "run", refused)
    s = collect.collect([clusters["deucalion"]]).servers[0]
    assert s.reachable is False
    assert "Connection refused" in (s.error or "")
    assert [a.code for a in s.alerts] == ["unreachable"]


def test_an_auth_denied_2fa_host_leads_with_the_configured_hint(monkeypatch):
    """A dead ControlMaster (Vega) fails every probe with an OpenSSH denial that reads like a broken
    key at a glance — and the terminal truncates the error, so the remedy comes first."""

    def denied(alias, command, *, timeout=25.0):
        return ssh.ProbeResult(
            rc=255, stderr="user1@login.vega.izum.si: Permission denied (gssapi-with-mic,keyboard-interactive).\n"
        )

    monkeypatch.setattr(ssh, "run", denied)
    cfg = config.parse_cluster({"name": "vega", "ssh": "vega", "auth_hint": "2FA lapsed — run `ssh vega` (OTP)"}, stem="vega")
    s = collect.collect([cfg]).servers[0]
    assert s.reachable is False
    assert (s.error or "").startswith("2FA lapsed")
    assert "Permission denied" in s.error  # the raw denial stays, behind the remedy
    assert [a.code for a in s.alerts] == ["unreachable"]
    assert "2FA lapsed" in s.alerts[0].message


def test_a_plain_network_failure_does_not_claim_the_auth_hint(monkeypatch):
    """`auth_hint` explains auth denials only: a VPN flap must keep its own message, or the row
    would tell the user to re-authenticate against a host that never asked."""

    def unroutable(alias, command, *, timeout=25.0):
        return ssh.ProbeResult(rc=255, stderr="ssh: connect to host vega port 22: No route to host\n")

    monkeypatch.setattr(ssh, "run", unroutable)
    cfg = config.parse_cluster({"name": "vega", "ssh": "vega", "auth_hint": "2FA lapsed — run `ssh vega` (OTP)"}, stem="vega")
    s = collect.collect([cfg]).servers[0]
    assert s.reachable is False
    assert "2FA lapsed" not in (s.error or "")
    assert "No route to host" in s.error


def test_connection_failures_are_classified_and_counted_on_the_link_and_a_success_resets_them(fleet, clusters, monkeypatch):
    """The probe gate backs off on ``link``, so what lands there decides how often a site sees a login."""
    vale = clusters["vale"]
    replies = {
        "denied": ssh.ProbeResult(rc=255, stderr="user@login.example.org: Permission denied (publickey).\n"),
        "refused": ssh.ProbeResult(rc=255, stderr="ssh: connect to host vale port 22: Connection refused\n"),
        "no ssh": ssh.ProbeResult(rc=ssh.RC_NO_EXEC, stderr="No such file or directory: 'ssh'", no_exec=True),
        "hung": ssh.ProbeResult(rc=ssh.RC_TIMEOUT, elapsed_s=25.0, timed_out=True),
    }

    def probe(reply, previous=None):
        run = fleet.run if reply is None else (lambda alias, command, *, timeout=25.0: replies[reply])
        monkeypatch.setattr(ssh, "run", run)
        return collect.collect_one(vale, set(collect.ALL_SECTIONS), previous=previous)

    assert probe(None).link is None  # a connection that has never failed has nothing to record
    first = probe("denied")
    assert (first.link.failure_kind, first.link.failures, first.link.error) == ("auth", 1, first.error)
    assert first.section_status["jobs"].failures == 0  # counted once, on the link, not once per section
    second = probe("denied", first)
    assert (second.link.failure_kind, second.link.failures) == ("auth", 2)
    network = probe("refused", second)
    assert (network.link.failure_kind, network.link.failures) == ("transport", 1)  # a different failure: a new streak
    assert probe("no ssh", network).link.failures == 2
    hung = probe("hung", network)
    assert (hung.link.failure_kind, hung.link.failures) == ("timeout", 2)  # refused, then hung: one outage

    recovered = probe(None, hung)
    assert (recovered.link.failure_kind, recovered.link.failures, recovered.link.error) == (None, 0, None)
    assert recovered.link.last_success_at == recovered.probed_at

    fleet.rc_on[("vale", "queue")] = 7  # the server answers; one section of the answer is unusable
    unparsed = probe(None, recovered)
    assert unparsed.reachable is True and unparsed.link.failures == 0
    assert (unparsed.section_status["jobs"].failure_kind, unparsed.section_status["jobs"].failures) == ("parse", 1)
    assert probe(None, unparsed).section_status["jobs"].failures == 2
    del fleet.rc_on[("vale", "queue")]
    assert probe(None, unparsed).section_status["jobs"].failure_kind is None


def test_a_disabled_server_is_not_probed_at_all(clusters):
    """The network guard is armed: if this probed anything the test would fail with AssertionError."""
    cfg = config.parse_cluster(
        {"name": "gone", "ssh": "gone", "status": "access_expired", "status_note": "key lapsed"},
        stem="gone",
    )
    s = collect.collect([cfg]).servers[0]
    assert s.reachable is False
    assert [a.code for a in s.alerts] == ["disabled"]
    assert s.alerts[0].severity is Severity.INFO
    assert s.severity is Severity.INFO
    assert s.error == "key lapsed"


def test_a_server_marked_out_of_service_shows_its_grants_with_the_reason_not_its_last_readings(fleet, clusters):
    first = collect.collect([clusters["meluxina"]])
    assert [b.kind for b in first.servers[0].budgets] == [BudgetKind.QUOTA, BudgetKind.QUOTA]
    gone = dataclasses.replace(clusters["meluxina"], status="access_expired", status_note="project ended")

    s = collect.collect([gone], previous=first).servers[0]
    assert [(b.grant, b.kind, b.used, b.note) for b in s.budgets] == [
        ("p1", BudgetKind.NONE, None, "project ended"),
        ("p2", BudgetKind.NONE, None, "project ended"),
    ]
    assert s.section_status[collect.BUDGET].error is None
    assert s.section_status[collect.JOBS].error == "disabled: project ended"
    assert [a.code for a in s.alerts] == ["disabled"] and s.severity is Severity.INFO


def test_a_config_that_does_not_load_is_a_critical_row(clusters):
    cfg = config.ClusterConfig(name="broken", error="mapping values are not allowed here")
    s = collect.collect([cfg]).servers[0]
    assert [a.code for a in s.alerts] == ["config"]
    assert s.severity is Severity.CRIT


# --------------------------------------------------------------------------- progress and interruption
def test_results_are_reported_as_servers_finish_and_keep_the_config_order(fleet, clusters):
    started, seen = [], []
    cfgs = [clusters[n] for n in ("vale", "meluxina", "elm")]
    snap = collect.collect(cfgs, on_start=started.extend, on_result=lambda row: seen.append(row.name))
    assert started == ["vale", "meluxina", "elm"] and sorted(seen) == sorted(started)
    assert [s.name for s in snap.servers] == started


def test_an_interrupt_sets_the_cancel_event_for_the_probes_still_running(clusters, monkeypatch):
    def run(alias, command, *, timeout=25.0, cancel_event=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(ssh, "run", run)
    cancel = threading.Event()
    with pytest.raises(KeyboardInterrupt):
        collect.collect([clusters["vale"]], cancel_event=cancel)
    assert cancel.is_set()


def test_an_interrupt_while_the_threads_start_stops_the_probes_already_running(clusters, monkeypatch):
    """The first server's probe is running when Ctrl-C arrives during the second submission."""
    stopped = threading.Event()

    def run(alias, command, *, timeout=25.0, cancel_event=None):
        if cancel_event is not None and cancel_event.wait(5):
            stopped.set()
            return ssh.ProbeResult(rc=ssh.RC_CANCELLED, cancelled=True)
        return ssh.ProbeResult(rc=255, stderr="not cancelled\n")

    class InterruptedPool(collect.ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            if getattr(self, "submitted", 0):
                raise KeyboardInterrupt
            self.submitted = 1
            return super().submit(*args, **kwargs)

    monkeypatch.setattr(ssh, "run", run)
    monkeypatch.setattr(collect, "ThreadPoolExecutor", InterruptedPool)
    cancel = threading.Event()
    with pytest.raises(KeyboardInterrupt):
        collect.collect([clusters["vale"], clusters["meluxina"]], cancel_event=cancel)
    assert cancel.is_set() and stopped.is_set()


# --------------------------------------------------------------------------- alerts
def test_blocked_jobs_beat_the_missing_estimate_message(fleet, clusters, probe_text, monkeypatch):
    """A job SLURM refuses to schedule waits forever while looking normal in squeue. That is the
    alert worth interrupting for; "no estimate yet" is not, and must not mask it."""
    fleet.routes[("meluxina", "queue")] = "queue/synth_unknown_start.txt"
    s = collect.collect([clusters["meluxina"]], {collect.JOBS}).servers[0]
    codes = [a.code for a in s.alerts]
    assert "jobs_blocked" in codes
    assert "jobs_no_estimate" not in codes
    assert s.severity is Severity.CRIT


def test_pending_jobs_with_no_estimate_are_only_a_note(clusters, monkeypatch):
    """Same shape as the blocked fixture, minus the blocked job: nothing runs in `dev`, so there is
    no slot to point at either."""
    text = (
        "2026-08-05T12:00:00\n@@ME\nuser1\n@@ALL\n"
        "900003|PENDING|0:00|1|(Resources)|N/A|1|dev|acct1|user1|1:00:00|N/A|N/A|job3\n"
    )
    monkeypatch.setattr(
        ssh,
        "run",
        lambda alias, command, timeout=25.0: ssh.ProbeResult(rc=0, stdout=terminate_queue(text, queue_nonce_of(command))),
    )
    # batch=False: this fake answers one probe, not a batched reply. The transport is not what is
    # under test here — `test_batch.py` shows the two produce the same snapshot.
    s = collect.collect([clusters["meluxina"]], {collect.JOBS}, batch=False).servers[0]
    assert [a.code for a in s.alerts] == ["jobs_no_estimate"]
    assert s.alerts[0].severity is Severity.INFO


def test_a_queue_reply_without_the_user_name_is_an_error_not_an_empty_queue(clusters, monkeypatch):
    """The user's jobs are the rows of the user `id -un` printed; without that line none would read as theirs."""
    text = "2026-08-05T12:00:00\n@@ME\n@@ALL\n900003|PENDING|0:00|1|(Resources)|N/A|1|dev|acct1|user1|1:00:00|N/A|N/A|job3\n"
    monkeypatch.setattr(ssh, "run", lambda alias, command, timeout=25.0: ssh.ProbeResult(rc=0, stdout=text))
    s = collect.collect([clusters["meluxina"]], {collect.JOBS}, batch=False).servers[0]
    assert "queue reply has no user name" in s.section_status[collect.JOBS].error
    assert s.jobs == []


def test_a_slot_number_does_not_count_as_a_start_estimate(fleet, clusters, probe_text):
    """vale's pending job gets a "the slot frees in 10m" number, but SLURM itself said N/A — which is
    what the note is about."""
    fleet._load = lambda path: probe_text(path).replace("(JobArrayTaskLimit)", "(Priority)")
    s = collect.collect([clusters["vale"]], {collect.JOBS}).servers[0]
    assert [a.code for a in s.alerts] == ["jobs_no_estimate"]
    assert s.jobs[0].eta_kind.value == "slot"


def test_a_job_held_by_its_own_array_limit_raises_no_note_and_a_priority_wait_still_does(fleet, clusters, probe_text):
    held = collect.collect([clusters["vale"]], {collect.JOBS}).servers[0]
    assert held.jobs[0].reason == "(JobArrayTaskLimit)" and held.jobs[0].eta_kind is not EtaKind.ESTIMATE
    assert held.alerts == []
    fleet._load = lambda path: probe_text(path).replace("(JobArrayTaskLimit)", "(Priority)")
    waiting = collect.collect([clusters["vale"]], {collect.JOBS}).servers[0]
    assert [(a.code, a.severity) for a in waiting.alerts] == [("jobs_no_estimate", Severity.INFO)]


def test_grant_expiry_alerts(fleet, monkeypatch):
    ended = config.parse_cluster(
        {
            "name": "ended",
            "ssh": "vale",
            "allocations": {"g": {"account": "acct1", "current": True, "ends": "2020-01-01", "limit": 10}},
            "budget_probe": "q",
        },
        stem="ended",
    )
    s = collect.collect([ended], {collect.BUDGET}).servers[0]
    assert [a.code for a in s.alerts] == ["grant_ended"]
    assert s.severity is Severity.CRIT


def test_a_grant_on_a_server_without_a_budget_probe_keeps_its_end_date_and_its_alerts():
    """The file alone says when a grant ends; no reading is needed for the expiry alerts."""
    today = date(2026, 11, 20)
    grants = {
        "main": {"account": "acct-a", "limit": 1000, "units": "node-h", "ends": "2026-11-30"},
        "old": {"account": "acct-b", "limit": 1000, "ends": "2026-01-01"},
    }
    cfg = config.parse_cluster({"name": "soon", "local": True, "allocations": grants}, stem="soon")
    s = collect.collect([cfg], {collect.BUDGET}, today=today).servers[0]
    assert [(b.grant, b.kind, b.ends, b.days_left, b.grant_state, b.note) for b in s.budgets] == [
        ("main", BudgetKind.NONE, date(2026, 11, 30), 10, "expiring", "no probe configured"),
        ("old", BudgetKind.NONE, date(2026, 1, 1), -323, "expired", "no probe configured"),
    ]
    assert [a.code for a in s.alerts] == ["grant_expiring", "grant_ended"] and s.severity is Severity.CRIT
    assert s.section_status[collect.BUDGET].error is None and s.reachable is False  # nothing was asked


def test_a_nearly_spent_quota_alerts_for_the_hot_grant_only(fleet, clusters, monkeypatch):
    monkeypatch.setattr(
        ssh,
        "run",
        lambda alias, command, timeout=25.0: ssh.ProbeResult(
            rc=0, stdout="account=p1 used=130 limit=140 unit=node-h\naccount=p2 used=1 limit=140 unit=node-h"
        ),
    )
    s = collect.collect([clusters["meluxina"]], {collect.BUDGET}, batch=False).servers[0]
    assert [a.code for a in s.alerts] == ["budget_high"]
    assert "p1" in s.alerts[0].message  # names the grant that is hot, not just the cluster
    assert s.budgets[0].frac == pytest.approx(130 / 140)
    assert s.budgets[1].frac == pytest.approx(1 / 140)


@pytest.mark.parametrize(("used", "tier"), [(1700, Severity.WARN), (1770, Severity.CRIT), (1790, Severity.CRIT)])
def test_a_grant_that_is_all_but_spent_is_critical_in_its_alert_and_its_row(clusters, monkeypatch, used, tier):
    reply = ssh.ProbeResult(rc=0, stdout=f"account=proj1acct used={used} limit=1800 unit=node-h")
    monkeypatch.setattr(ssh, "run", lambda alias, command, timeout=25.0: reply)
    s = collect.collect([clusters["deucalion"]], {collect.BUDGET}, batch=False).servers[0]
    assert [(a.code, a.severity) for a in s.alerts if a.code == "budget_high"] == [("budget_high", tier)]
    assert [b.severity for b in s.budgets if b.account == "proj1acct"] == [tier]


@pytest.mark.parametrize("frac", [float("inf"), float("nan")])
def test_a_share_that_is_not_finite_raises_no_budget_alert(clusters, frac):
    """A cache file written by an earlier version may hold such a share; no alert quotes it as a percentage."""
    from compute.model import Budget, ServerSnapshot

    snap = ServerSnapshot("deucalion", budgets=[Budget(BudgetKind.QUOTA, used=1.0, limit=0.0, frac=frac, unit="node-h")])
    collect.derive_alerts(clusters["deucalion"], snap, probed=False)
    assert [a.code for a in snap.alerts if a.code in ("budget_high", "disk_high")] == []


def test_an_alert_names_the_grant_by_its_key_like_the_budget_table(clusters, monkeypatch):
    reply = ssh.ProbeResult(rc=0, stdout="account=proj1acct used=1700 limit=1800 unit=node-h")
    monkeypatch.setattr(ssh, "run", lambda alias, command, timeout=25.0: reply)
    s = collect.collect([clusters["deucalion"]], {collect.BUDGET}, batch=False).servers[0]
    assert [a.message for a in s.alerts if a.code == "budget_high"] == ["deucalion: grant proj1 94% consumed"]


def test_severity_rollup_takes_the_worst_and_ignores_unknown():
    assert collect.worst(Severity.OK, Severity.WARN, Severity.INFO) is Severity.WARN
    assert collect.worst(Severity.UNKNOWN, Severity.OK) is Severity.OK
    assert collect.worst(Severity.CRIT, Severity.WARN) is Severity.CRIT
    assert collect.worst() is Severity.UNKNOWN


# --------------------------------------------------------------------------- fleet level
def test_every_configured_server_gets_a_row_even_when_it_answers_nothing(fleet, clusters):
    names = ["vale", "meluxina", "elm", "oak", "deucalion"]
    snap = collect.collect([clusters[n] for n in names])
    assert [s.name for s in snap.servers] == names  # input order preserved
    assert snap.generated_at is not None
    assert snap.schema_version == 3
    # deucalion has no route in the fake fleet: it must come back as a row, not as an exception.
    assert next(s for s in snap.servers if s.name == "deucalion").reachable is False


def test_failed_queue_refresh_keeps_last_good_jobs_and_capacity(fleet, clusters):
    first = collect.collect([clusters["vale"]], {collect.JOBS})
    previous = first.servers[0]
    old_jobs = [job.to_json() for job in previous.jobs]
    old_capacity = (previous.capacity.jobs_running, previous.capacity.jobs_pending)
    old_success = previous.section_status[collect.JOBS].last_success_at

    fleet.rc_on[("vale", "queue")] = 7
    current = collect.collect([clusters["vale"]], {collect.JOBS}, previous=first).servers[0]

    assert [job.to_json() for job in current.jobs] == old_jobs
    assert (current.capacity.jobs_running, current.capacity.jobs_pending) == old_capacity
    status = current.section_status[collect.JOBS]
    assert status.error == "exit 7"
    assert status.last_success_at == old_success
    assert status.last_attempt_at > old_success


def test_budget_parse_failure_keeps_last_good_values(fleet, clusters):
    cfg = dataclasses.replace(clusters["meluxina"], budget_min_interval=0)
    first = collect.collect([cfg], {collect.BUDGET})
    old = first.servers[0]
    old_values = [budget.to_json() for budget in old.budgets]
    old_success = old.section_status[collect.BUDGET].last_success_at
    fleet.routes.pop(("meluxina", "budget"))

    current = collect.collect([cfg], {collect.BUDGET}, previous=first).servers[0]

    assert [budget.to_json() for budget in current.budgets] == old_values
    status = current.section_status[collect.BUDGET]
    assert status.error is not None and "no usage row" in status.error
    assert status.last_success_at == old_success


def test_a_budget_only_timeout_fails_the_budget_section_not_the_server(fleet, clusters):
    """`hpc budget` asks one slow site tool; running out of time there says nothing about the host."""
    cfg = dataclasses.replace(clusters["vale"], budget_min_interval=0)
    first = collect.collect([cfg])
    old_jobs = [job.to_json() for job in first.servers[0].jobs]
    old_budgets = [budget.to_json() for budget in first.servers[0].budgets]
    fleet.timeout_on.add("vale")

    current = collect.collect([cfg], {collect.BUDGET}, previous=first).servers[0]

    assert current.reachable is True and current.error is None and current.link is None
    assert old_jobs and [job.to_json() for job in current.jobs] == old_jobs
    assert [budget.to_json() for budget in current.budgets] == old_budgets
    assert "timed out" in current.section_status[collect.BUDGET].error
    assert current.section_status[collect.JOBS].error is None
    assert [a.code for a in current.alerts if a.code in ("unreachable", "probe_error")] == ["probe_error"]

    # The same timeout with the queue in scope, or a refused connection, is still the server's failure.
    assert collect.collect([cfg], previous=first).servers[0].reachable is False
    fleet.timeout_on.clear()
    fleet.routes = {key: path for key, path in fleet.routes.items() if key[0] != "vale"}
    refused = collect.collect([cfg], {collect.BUDGET}, previous=first).servers[0]
    assert refused.reachable is False and refused.link.failure_kind == "transport"


def test_a_budget_tool_that_hangs_after_it_started_is_reported_once(fleet, clusters, monkeypatch):
    """The reply is cut off inside the budget section: its opening marker arrived, its end did not.
    Both the transport and the budget-only-timeout summary see that failure; the row says it once."""
    from compute.probes import batch

    cfg = dataclasses.replace(clusters["vale"], budget_min_interval=0)
    first = collect.collect([cfg])

    def cut_off(alias, command, **_kwargs):
        stdout = batch.marker("budget", nonce_of(command)) + "\n"
        return ssh.ProbeResult(rc=ssh.RC_TIMEOUT, stdout=stdout, elapsed_s=25, timed_out=True)

    monkeypatch.setattr(ssh, "run", cut_off)

    current = collect.collect([cfg], {collect.BUDGET}, previous=first).servers[0]

    assert current.reachable is True
    reported = [a.message for a in current.alerts if a.code == "probe_error"]
    assert reported == ["vale: budget data unreadable — timed out after 25s"]
    assert [a.section for a in current.alerts if a.code == "probe_error"] == ["budget"]


def test_a_reason_every_grant_shares_is_said_once(clusters, monkeypatch):
    refused = ssh.ProbeResult(rc=0, stdout="[ERROR] Wait at least 10 seconds before calling again\n")
    monkeypatch.setattr(ssh, "run", lambda alias, command, timeout=25.0: refused)
    s = collect.collect([clusters["meluxina"]], {collect.BUDGET}, batch=False).servers[0]
    assert len(s.budgets) == 2
    assert s.section_status[collect.BUDGET].error == "[ERROR] Wait at least 10 seconds before calling again"


def test_each_probe_error_names_the_section_it_is_about(fleet, clusters):
    fleet.rc_on[("vale", "queue")] = 3
    fleet.rc_on[("elm", "procs")] = 3
    snap = collect.collect([clusters["vale"], clusters["elm"]], {collect.JOBS, collect.GPUS})
    tagged = {s.name: [a.section for a in s.alerts if a.code == "probe_error"] for s in snap.servers}
    assert tagged == {"vale": ["jobs"], "elm": ["gpus"]}  # a workstation's pair is recorded under the cards
    jobs_only = collect.collect([clusters["elm"]], {collect.JOBS}).servers[0]
    assert [a.section for a in jobs_only.alerts if a.code == "probe_error"] == ["jobs"]


def test_a_workstation_pair_that_did_not_run_is_named_as_a_workstation_probe(clusters, monkeypatch):
    def broken(alias, command, **_kwargs):
        raise RuntimeError("no transport")

    monkeypatch.setattr(ssh, "run", broken)
    s = collect.collect([clusters["elm"]], {collect.GPUS}).servers[0]
    assert s.section_status[collect.GPUS].error == "workstation probe did not complete both cards and processes"


def test_one_unreadable_account_does_not_freeze_the_other_grants(monkeypatch):
    """A newly registered account the site tool does not print yet is that account's problem alone."""
    accounts = {name: {"account": name, "limit": 100, "units": "node-h"} for name in ("a1", "a2", "a3")}
    cfg = config.parse_cluster({"name": "three", "ssh": "three", "allocations": accounts, "budget_probe": "q"}, stem="three")
    cfg = dataclasses.replace(cfg, budget_min_interval=0)

    def probe(stdout, previous=None):
        monkeypatch.setattr(ssh, "run", lambda alias, command, timeout=25.0: ssh.ProbeResult(rc=0, stdout=stdout))
        return collect.collect_one(cfg, {collect.BUDGET}, batch=False, previous=previous)

    two = "account=a1 used=10\naccount=a2 used=20\n"
    first = probe(two)  # no earlier reading of a3: it is an ERROR row, the other two are answered
    assert [b.kind for b in first.budgets] == [BudgetKind.QUOTA, BudgetKind.QUOTA, BudgetKind.ERROR]
    assert first.section_status[collect.BUDGET].error is None

    full = probe(two + "account=a3 used=30\n", first)
    third = full.budgets[2]
    later = probe("account=a1 used=11\naccount=a2 used=21\n", full)
    assert [(b.account, b.used) for b in later.budgets] == [("a1", 11.0), ("a2", 21.0), ("a3", 30.0)]
    assert later.budgets[2].probed_at == third.probed_at and "no usage row for account a3" in later.budgets[2].note
    assert later.budgets[0].probed_at > third.probed_at
    assert later.section_status[collect.BUDGET].error is None
    # The section succeeded, so nothing else says a3's row is old: each partial answer is one warning.
    assert [(a.code, a.severity, a.message) for a in first.alerts + later.alerts] == [
        ("budget_partial", Severity.WARN, "three: budget not read for 1 of 3 grant(s) (a3) — no earlier reading"),
        ("budget_partial", Severity.WARN, "three: budget not read for 1 of 3 grant(s) (a3) — the last reading is shown"),
    ]
    assert later.severity is Severity.WARN and full.alerts == []

    none = probe("", later)  # every row unreadable: the section fails and the whole list is kept
    assert none.section_status[collect.BUDGET].error is not None
    assert [a.code for a in none.alerts] == ["probe_error"]
    assert [(b.account, b.used) for b in none.budgets] == [("a1", 11.0), ("a2", 21.0), ("a3", 30.0)]


def test_an_account_the_registry_does_not_list_is_a_warning_and_survives_a_run_that_reuses_the_budget(monkeypatch):
    cfg = config.parse_cluster(
        {"name": "one", "ssh": "one", "allocations": {"g": {"account": "a1", "limit": 100}}, "budget_probe": "q"}, stem="one"
    )

    def probe(stdout, previous=None, cfg=cfg):
        monkeypatch.setattr(ssh, "run", lambda alias, command, timeout=25.0: ssh.ProbeResult(rc=0, stdout=stdout))
        return collect.collect_one(cfg, {collect.BUDGET}, batch=False, previous=previous)

    first = probe("account=a1 used=10\naccount=new-acct3 used=0 limit=1000\n")
    assert first.unlisted_accounts == ["new-acct3"] and [b.account for b in first.budgets] == ["a1"]
    assert [(a.code, a.severity, a.message) for a in first.alerts] == [
        (
            "unlisted_account",
            Severity.WARN,
            "one: the site reports account new-acct3, which the cluster file does not list — add it to the file's "
            "allocations (`hpc doctor` shows where the file is)",
        )
    ]
    # Inside budget_min_interval the budget is reused: the list comes along, and so does the alert.
    again = probe("", first)
    assert again.unlisted_accounts == ["new-acct3"] and [a.code for a in again.alerts] == ["unlisted_account"]
    # Listed since (here: no longer printed): the next real probe clears it.
    cleared = probe("account=a1 used=11\n", again, dataclasses.replace(cfg, budget_min_interval=0))
    assert cleared.unlisted_accounts == [] and cleared.alerts == []


def test_first_budget_parse_failure_retains_an_error_row(fleet, clusters):
    fleet.routes.pop(("meluxina", "budget"))
    current = collect.collect([clusters["meluxina"]], {collect.BUDGET}).servers[0]
    assert current.budgets[0].kind is BudgetKind.ERROR
    assert current.section_status[collect.BUDGET].error is not None


def test_failed_budget_attempt_is_rate_limited_while_jobs_refresh(fleet, clusters):
    cfg = dataclasses.replace(clusters["meluxina"], budget_min_interval=60)
    first = collect.collect([cfg])
    prior = first.servers[0]
    prior_status = prior.section_status[collect.BUDGET]
    prior_status.last_attempt_at -= timedelta(seconds=61)
    for row in prior.budgets:
        row.probed_at -= timedelta(seconds=61)
    prior_values = [row.to_json() for row in prior.budgets]
    prior_success = prior_status.last_success_at

    fleet.routes.pop(("meluxina", "budget"))
    failed = collect.collect([cfg], previous=first)
    failed_row = failed.servers[0]
    failed_status = failed_row.section_status[collect.BUDGET]
    assert fleet.count("meluxina", "budget") == 2
    assert fleet.count("meluxina", "queue") == 2
    assert [row.to_json() for row in failed_row.budgets] == prior_values
    assert failed_status.error is not None
    assert failed_status.last_success_at == prior_success
    failed_attempt = failed_status.last_attempt_at

    same_interval = collect.collect([cfg], previous=failed).servers[0]
    assert fleet.count("meluxina", "budget") == 2
    assert fleet.count("meluxina", "queue") == 3
    assert [row.to_json() for row in same_interval.budgets] == prior_values
    assert same_interval.section_status[collect.BUDGET] == failed_status

    failed_status.last_attempt_at -= timedelta(seconds=61)
    fleet.routes[("meluxina", "budget")] = "budget/meluxina_probe.txt"
    refreshed = collect.collect([cfg], previous=failed).servers[0]
    assert fleet.count("meluxina", "budget") == 3
    assert fleet.count("meluxina", "queue") == 4
    assert refreshed.section_status[collect.BUDGET].error is None
    assert refreshed.section_status[collect.BUDGET].last_attempt_at > failed_attempt


def test_first_failed_budget_attempt_is_rate_limited_without_claiming_success(fleet, clusters):
    fleet.routes.pop(("meluxina", "budget"))
    failed = collect.collect([clusters["meluxina"]])
    failed_row = failed.servers[0]
    failed_status = failed_row.section_status[collect.BUDGET]
    observed_at = failed_row.budgets[0].probed_at

    same_interval = collect.collect([clusters["meluxina"]], previous=failed).servers[0]

    assert fleet.count("meluxina", "budget") == 1
    assert fleet.count("meluxina", "queue") == 2
    assert same_interval.budgets[0].kind is BudgetKind.ERROR
    assert same_interval.budgets[0].probed_at == observed_at
    assert same_interval.section_status[collect.BUDGET] == failed_status
    assert failed_status.last_success_at is None


def test_first_budget_transport_failure_is_rate_limited_while_jobs_recover(fleet, clusters):
    fleet.timeout_on.add("meluxina")
    failed = collect.collect([clusters["meluxina"]])
    failed_row = failed.servers[0]
    failed_status = failed_row.section_status[collect.BUDGET]
    assert failed_row.budgets[0].kind is BudgetKind.NONE
    assert failed_row.budgets[0].probed_at is None
    assert failed_status.error is not None
    assert failed_status.last_success_at is None

    fleet.timeout_on.clear()
    recovered = collect.collect([clusters["meluxina"]], previous=failed).servers[0]

    assert fleet.count("meluxina", "queue") == 1
    assert fleet.count("meluxina", "budget") == 0
    assert recovered.section_status[collect.JOBS].error is None
    assert recovered.section_status[collect.JOBS].last_success_at is not None
    assert recovered.budgets[0].kind is BudgetKind.NONE
    assert recovered.budgets[0].probed_at is None
    assert recovered.section_status[collect.BUDGET] == failed_status


def test_legacy_budget_reuse_requires_a_budget_specific_timestamp(fleet, clusters):
    first = collect.collect([clusters["meluxina"]], {collect.BUDGET})
    row = first.servers[0]
    now = row.budgets[0].probed_at + timedelta(seconds=1)

    row.section_status[collect.BUDGET].last_attempt_at = None
    assert collect.reusable_budgets(clusters["meluxina"], row, now) is None

    row.section_status = None
    assert collect.reusable_budgets(clusters["meluxina"], row, now) is not None

    for budget in row.budgets:
        budget.probed_at = None
    assert collect.reusable_budgets(clusters["meluxina"], row, now) is None


def test_box_cards_and_processes_replace_as_one_unit(fleet, clusters):
    first = collect.collect([clusters["elm"]], {collect.GPUS})
    previous = first.servers[0]
    old_cards = [card.to_json() for card in previous.gpus]
    old_capacity = dataclasses.asdict(previous.capacity)
    fleet.rc_on[("elm", "procs")] = 3

    current = collect.collect([clusters["elm"]], {collect.GPUS}, previous=first).servers[0]

    assert [card.to_json() for card in current.gpus] == old_cards
    assert dataclasses.asdict(current.capacity) == old_capacity
    assert "procs: exit 3" in current.section_status[collect.GPUS].error


def test_unrequested_section_metadata_is_carried_unchanged(fleet, clusters):
    first = collect.collect([clusters["vale"]])
    old_budget_status = dataclasses.replace(first.servers[0].section_status[collect.BUDGET])
    current = collect.collect([clusters["vale"]], {collect.JOBS}, previous=first).servers[0]
    assert current.section_status[collect.BUDGET] == old_budget_status
    assert current.section_status[collect.JOBS].last_attempt_at > first.servers[0].section_status[collect.JOBS].last_attempt_at


def test_the_queue_is_one_squeue_call_and_ssh_runs_in_batch_mode_with_keepalives():
    queue = slurm.queue_command("0123456789abcdef")
    assert queue.startswith("date +%Y-%m-%dT%H:%M:%S;")
    assert "echo @@ME; id -un; " in queue
    # the format is the ported one; only the per-call terminator after the job name is added
    # (the format goes in SQUEUE_FORMAT, not `-o`, so the per-call nonce is in no command line)
    assert "echo @@ALL; unset SQUEUE_FORMAT2; SQUEUE_FORMAT='%i|%T|%M|%D|%R|%S|%Q|%P|%a|%u|%l|%b|%e|%j|0123456789abcdef' squeue -h 2>/dev/null; " in queue
    assert queue.count("squeue") == 1  # one scheduler RPC per poll
    assert ssh.SSH_BASE[:5] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    assert "ServerAliveInterval=5" in ssh.SSH_BASE and "ServerAliveCountMax=3" in ssh.SSH_BASE
