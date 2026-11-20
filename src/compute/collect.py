"""Probe the servers in parallel and turn what came back into one typed snapshot.

Every probe of a server goes through ``collect_one``, and how alarming a result is gets decided before
any view sees it: the alerts here, a budget's level in ``budget_severity`` and a job's in
``slurm._job_severity``. A probe per view and a level recomputed in each renderer would probe a
cluster's nodes twice and show the same condition yellow in one view and red in another.

Four rules:

* **One probe, many consumers.** The node table and the "N of M GPUs free" cell come from the same
  ``parse_nodes`` result. There is no second round-trip to disagree with the first.
* **One round-trip, many probes.** Everything a server owes is concatenated behind markers and asked
  in a single ssh call (``probes/batch.py``); ``--no-batch`` walks the same list serially instead.
  The two transports share the ``_apply_*`` functions, so they cannot produce different snapshots.
* **A slow server is never a slow fleet.** Each server gets a hard wall-clock deadline; whatever it
  has not answered by then is dropped and it reports ``reachable=False`` with a reason. On a site
  whose login certificate lapses every few hours, one unreachable server is the normal case.
* **Severity is decided before rendering.** ``Alert.code`` is the stable machine-readable name; the
  message beside it is not, and no renderer re-derives either.
"""

from __future__ import annotations

import dataclasses
import math
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

from . import config, gate, history
from .config import ClusterConfig
from .model import (
    ALL_SECTIONS,
    BUDGET,
    FAIL_AUTH,
    FAIL_PARSE,
    FAIL_TIMEOUT,
    FAIL_TRANSPORT,
    GPUS,
    JOBS,
    NODES,
    Alert,
    Budget,
    BudgetKind,
    EtaKind,
    FleetSnapshot,
    Kind,
    SectionStatus,
    ServerSnapshot,
    Severity,
    epoch,
)
from .probes import batch as batching
from .probes import budget as budget_probe
from .probes import gpu, slurm, ssh

#: Wall clock a single server may consume across all of its probes.
DEFAULT_DEADLINE_S = 40.0
#: Wall clock a single probe may consume.
DEFAULT_TIMEOUT_S = 25.0
MAX_WORKERS = 8

#: Ordering used to fold several severities into one. UNKNOWN ranks lowest so "could not tell"
#: never outranks a real finding, and never suppresses OK either.
_RANK = {Severity.UNKNOWN: 0, Severity.OK: 1, Severity.INFO: 2, Severity.WARN: 3, Severity.CRIT: 4}


def worst(*severities: Severity) -> Severity:
    """The most alarming of the given severities (UNKNOWN when there are none)."""
    return max(severities, key=lambda s: _RANK[s], default=Severity.UNKNOWN)


@dataclass(slots=True)
class _Deadline:
    """A shrinking time budget. Every probe asks it how long it may take."""

    ends_at: float
    per_probe: float = DEFAULT_TIMEOUT_S

    def remaining(self) -> float:
        return self.ends_at - time.monotonic()

    def timeout(self) -> float | None:
        """Seconds the next probe may run, or ``None`` when the budget is already spent."""
        left = self.remaining()
        return min(self.per_probe, left) if left > 0.5 else None

    def combined(self, sections: int) -> float | None:
        """Seconds one batched call may run: what its sections would have gotten, capped by the budget."""
        left = self.remaining()
        return min(self.per_probe * sections, left) if left > 0.5 else None


# --------------------------------------------------------------------------- appliers
# One function per probe section, shared by the batched and the per-probe transport so the two
# cannot drift: batching changes how the text arrives, never what is made of it. A transport hands
# over only a section whose command exited 0; what an applier still has to judge is the text.
def _apply_queue(snap: ServerSnapshot, res: ssh.ProbeResult, nonce: str) -> None:
    if not all(marker in res.stdout for marker in ("@@ME", "@@ALL")):
        raise ValueError("queue reply is missing required markers")
    q = slurm.parse_queue(res.stdout, nonce)
    if not q.now:
        raise ValueError("queue reply has no server timestamp (no YYYY-MM-DDTHH:MM:SS line before @@ME)")
    if not q.user:
        # The user's jobs are selected by this name; without it no job would read as the user's.
        raise ValueError("queue reply has no user name")
    snap.jobs = q.jobs
    snap.capacity.jobs_running = q.counts.get("RUNNING", 0)
    snap.capacity.jobs_pending = q.counts.get("PENDING", 0)


def _apply_nodes(snap: ServerSnapshot, res: ssh.ProbeResult) -> None:
    if "@@JOBS" not in res.stdout:
        raise ValueError("node reply is missing the jobs marker")
    n = slurm.parse_nodes(res.stdout)
    snap.nodes = n.rows
    snap.capacity.gpus_free = n.gpus_free
    snap.capacity.gpus_total = n.gpus_total
    snap.capacity.nodes_total = len(n.rows)
    snap.capacity.nodes_idle = n.nodes_idle


def _apply_cards(snap: ServerSnapshot, res: ssh.ProbeResult) -> None:
    parsed = gpu.parse_cards(res.stdout)
    if not parsed.ok:
        raise ValueError("GPU inventory returned no cards")
    snap.gpus = parsed.cards


def _apply_procs(snap: ServerSnapshot, res: ssh.ProbeResult) -> None:
    procs = gpu.parse_procs(res.stdout)
    if not procs.cards or not procs.me:
        raise ValueError("process reply is missing GPU inventory or user identity")
    gpu.attach_procs(snap.gpus, procs.procs)
    # A workstation has no queue: the user's processes that hold a GPU are the user's running jobs.
    snap.capacity.jobs_running = sum(1 for p in procs.procs if p.mine)
    snap.capacity.jobs_pending = 0


def _apply_budget(
    snap: ServerSnapshot,
    res: ssh.ProbeResult,
    plan: budget_probe.BudgetPlan,
    previous: list[Budget] | None = None,
) -> None:
    budgets = budget_probe.interpret(plan, res)
    snap.budgets = budgets  # retain diagnostic ERROR rows when there is no last-good value yet
    snap.unlisted_accounts = list(plan.unlisted)
    # The one place a budget row is known to be a fresh answer (a reused budget never gets here, a
    # carried one is swapped in below), so this is where its reading goes into the history file.
    history.record(snap.name, budgets)
    errors = [b.note or "unreadable budget" for b in budgets if b.kind is BudgetKind.ERROR]
    if errors and len(errors) == len(budgets):
        raise ValueError("; ".join(dict.fromkeys(errors)))  # each distinct reason once
    # Some accounts answered: the section succeeded, and one unreadable account (a grant the site
    # tool does not print yet) must not freeze the others. The cache merge takes ``budgets`` whole,
    # so the per-account carry-over has to happen here, where the previous rows are still known.
    was = {b.account: b for b in previous or [] if b.account and b.kind not in (BudgetKind.ERROR, BudgetKind.NONE)}
    carried = [_carry_budget(b, was[b.account]) if b.kind is BudgetKind.ERROR and b.account in was else b for b in budgets]
    snap.budgets = carried


#: How the note of a budget row starts when its account was not in the latest answer and the row
#: shows the reading before it (``derive_alerts`` raises ``budget_partial`` for such rows).
KEPT_NOTE = "last reading kept"


def _carry_budget(failed: Budget, old: Budget) -> Budget:
    """``old``'s numbers (and their ``probed_at``) under this run's grant identity, with the reason kept."""
    kept = dataclasses.replace(
        old,
        grant=failed.grant,
        ends=failed.ends,
        days_left=failed.days_left,
        grant_state=failed.grant_state,
        resets=failed.resets,
        current=failed.current,
        note=f"{KEPT_NOTE} — {failed.note or 'unreadable budget'}",
    )
    kept.severity = budget_probe.budget_severity(kept)
    return kept


def _box_capacity(snap: ServerSnapshot) -> None:
    if snap.gpus:
        snap.capacity.gpus_total = len(snap.gpus)
        # The parser decided which cards are idle (OK); one whose memory is unknown is not counted free.
        snap.capacity.gpus_free = sum(1 for c in snap.gpus if c.severity is Severity.OK)


#: ``(section name, command, applier)`` — everything a transport needs to run one probe.
_Section = tuple[str, str, Callable[[ServerSnapshot, ssh.ProbeResult], None]]


def _sections(
    cfg: ClusterConfig,
    scope: set[str],
    plan: budget_probe.BudgetPlan | None,
    previous_budgets: list[Budget] | None = None,
    *,
    nonce: str,
) -> list[_Section]:
    """The probes this run owes this server, in the order their output is expected.

    ``nonce`` is this call's (``batching.new_nonce()``): it ends every queue row and, in the batched
    transport, carries every section marker, so nothing a job name prints can forge either."""
    out: list[_Section] = []
    if cfg.kind is Kind.BOX:
        if scope & {GPUS, JOBS}:
            out.append(("cards", gpu.GPU_PROBE, _apply_cards))
            out.append(("procs", gpu.MYPROCS, _apply_procs))
    else:
        if JOBS in scope:
            out.append(("queue", slurm.queue_command(nonce), lambda s, r: _apply_queue(s, r, nonce)))
        # Node data is probed once and feeds both the per-node table and the free-GPU counters.
        parts = _node_partitions(cfg)
        if NODES in scope and parts is not None:
            out.append(("nodes", slurm.node_command(parts), _apply_nodes))
    if plan is not None and plan.command:
        out.append(("budget", plan.command, lambda s, r, p=plan: _apply_budget(s, r, p, previous_budgets)))
    return out


def _run_probe(
    alias: str | None,
    command: str,
    timeout: float,
    cancel_event: threading.Event | None,
) -> ssh.ProbeResult:
    """Pass ``cancel_event`` only when there is one, so a test's ``ssh.run`` stand-in without it still works."""
    if cancel_event is None:
        return ssh.run(alias, command, timeout=timeout)
    return ssh.run(alias, command, timeout=timeout, cancel_event=cancel_event)


def _why(exc: Exception) -> str:
    """What a parser's exception says to the user. A ``ValueError`` is how the parsers refuse a reply
    and carries its own sentence; any other exception is unexpected, so its type is named too."""
    text = str(exc)
    return text if isinstance(exc, ValueError) and text else f"{type(exc).__name__}: {text}"


def _section_failed(snap: ServerSnapshot, name: str, why: str, tags: Mapping[str, str]) -> None:
    """One section of a reply was unreadable. Say which, once, and leave the rest of the row alone.
    ``tags`` maps the probe's name to the section whose status records it (``_tags``)."""
    alert = Alert("probe_error", Severity.WARN, f"{snap.name}: {name} data unreadable — {why}", tags.get(name))
    if alert not in snap.alerts:  # a transport and the run's own summary may both report a section
        snap.alerts.append(alert)


def _tags(applicable: set[str]) -> dict[str, str]:
    """Probe name -> the section whose status records its outcome. A workstation's cards and
    processes are one pair, recorded under the cards when they were asked for and else under the jobs."""
    pair = GPUS if GPUS in applicable else JOBS
    return {"queue": JOBS, "nodes": NODES, "budget": BUDGET, "cards": pair, "procs": pair}


def _connection_failed(result: ssh.ProbeResult) -> bool:
    """No remote command ran: ssh's own exit 255 (denied, refused, unreachable), no ssh to start, or
    a cancelled pass. Another call would fail the same way."""
    return result.cancelled or result.no_exec or result.rc == 255


#: What a missing ``nvidia-smi`` looks like to the probe: the remote shell's "command not found" exit.
NO_NVIDIA_SMI = "no nvidia-smi on this machine"


def _failure_text(name: str, result: ssh.ProbeResult) -> str:
    """Why a section did not succeed, in words: the first stderr line, or ``exit N``. A GPU section
    that exited 127 says what that means there instead of a bare number."""
    if name in ("cards", "procs") and result.rc == ssh.RC_NO_EXEC and not result.no_exec:
        return NO_NVIDIA_SMI
    return result.error_line


def _is_transport_failure(result: ssh.ProbeResult) -> bool:
    return result.timed_out or _connection_failed(result)


#: The outcome of a section the server's deadline left no time for.
_DEADLINE_SPENT = "server deadline exhausted before the section started"


# --------------------------------------------------------------------------- transports
def _probe_batched(
    cfg: ClusterConfig,
    sections: list[_Section],
    dl: _Deadline,
    snap: ServerSnapshot,
    cancel_event: threading.Event | None,
    tags: Mapping[str, str],
    nonce: str,
) -> tuple[list[ssh.ProbeResult], dict[str, str | None]]:
    """Every section in one ssh round-trip (the default), split back apart by its markers."""
    if not sections:
        return [], {}
    t = dl.combined(len(sections))
    if t is None:
        errors = dict.fromkeys((name for name, _, _ in sections), _DEADLINE_SPENT)
        for name, error in errors.items():
            _section_failed(snap, name, error, tags)
        return [], errors
    res = _run_probe(config.ssh_alias(cfg), batching.combine([(n, c) for n, c, _ in sections], nonce), t, cancel_event)
    chunks = batching.split_results(res.stdout, nonce)
    outcomes: dict[str, str | None] = {}

    for name, _cmd, apply in sections:
        framed = chunks.get(name)
        if framed is None:
            error = res.error_line or "section missing from the batched reply"
            outcomes[name] = error
            if not _is_transport_failure(res):
                _section_failed(snap, name, error, tags)
            continue
        if not framed.complete:
            error = res.error_line or "section completion marker missing from the batched reply"
            outcomes[name] = error
            _section_failed(snap, name, error, tags)
            continue
        part = dataclasses.replace(res, rc=framed.rc or 0, stdout=framed.text, stderr="", timed_out=False, cancelled=False)
        if not part.ok:
            error = _failure_text(name, part)
            outcomes[name] = error
            _section_failed(snap, name, error, tags)
            continue
        try:
            apply(snap, part)
        except Exception as exc:  # noqa: BLE001 — a broken section degrades that section only
            error = _why(exc)
            outcomes[name] = error
            _section_failed(snap, name, error, tags)
        else:
            outcomes[name] = None
    return [res], outcomes


def _probe_serial(
    cfg: ClusterConfig,
    sections: list[_Section],
    dl: _Deadline,
    snap: ServerSnapshot,
    cancel_event: threading.Event | None,
    tags: Mapping[str, str],
) -> tuple[list[ssh.ProbeResult], dict[str, str | None]]:
    """One ssh call per section: the ``--no-batch`` path, kept as the reference for the batched one."""
    alias = config.ssh_alias(cfg)
    results: list[ssh.ProbeResult] = []
    outcomes: dict[str, str | None] = {}
    for index, (name, command, apply) in enumerate(sections):
        t = dl.timeout()
        if t is None:
            break  # this section and the ones after it are marked below
        res = _run_probe(alias, command, t, cancel_event)
        results.append(res)
        if _connection_failed(res):
            # Nothing is wrong with this section: the connection is. The sections after it would
            # fail the same way, and each of them would be one more login for the site to count.
            outcomes.update(dict.fromkeys((rest for rest, _, _ in sections[index:]), res.error_line))
            break
        if not res.ok:
            error = _failure_text(name, res)
            outcomes[name] = error
            if not res.timed_out:  # a command that hung says nothing about the next one: go on
                _section_failed(snap, name, error, tags)
            continue
        try:
            apply(snap, res)
        except Exception as exc:  # noqa: BLE001 — same per-section guard the batched path has
            error = _why(exc)
            outcomes[name] = error
            _section_failed(snap, name, error, tags)
        else:
            outcomes[name] = None
    for name, _, _ in sections:
        if name not in outcomes:
            outcomes[name] = _DEADLINE_SPENT
            _section_failed(snap, name, _DEADLINE_SPENT, tags)
    return results, outcomes


def _node_partitions(cfg: ClusterConfig) -> str | None:
    """Partition scope for the per-node table, or ``None`` when this cluster opts out.

    Opt-in per cluster (``node_overview:``) rather than on by default: a node-by-node picture helps on
    a small cluster a group shares (is the hardware idle? did a GPU disappear?), but on a national
    system it is thousands of rows of other people's machines the user cannot act on.
    """
    if cfg.node_overview is None:
        return None
    return ",".join(cfg.node_overview)


def reusable_budgets(cfg: ClusterConfig, previous: ServerSnapshot | None, now: datetime) -> list[Budget] | None:
    """Cached budgets when their latest attempt is inside ``budget_min_interval``.

    The interval exists because some site tools are rate-limited: Meluxina's ``myquota`` refuses a
    second call within 10 s. The interval therefore starts on every attempt, including a failed one.
    Reuse carries the budget rows and their observation timestamps unchanged while every other
    requested section is still probed live.

    A snapshot records its attempts in ``section_status``. One without it (an older cache file) is
    reused only when a budget row has its own timestamp; the server row's timestamp does not prove
    that the budget was asked for.
    """
    if previous is None or cfg.budget_min_interval <= 0:
        return None
    bs = previous.budgets
    statuses = previous.section_status
    if statuses is not None:
        status = statuses.get(BUDGET)
        stamp = status.last_attempt_at if status is not None else None
    else:
        if not bs or all(b.kind is BudgetKind.NONE for b in bs):
            return None  # no metadata and no answered payload prove that a budget was attempted
        stamp = next((b.probed_at for b in bs if b.probed_at is not None), None)
    if stamp is None:
        return None
    # The same arithmetic the probe gate uses for the budget floor. The gate decides first, for every
    # caller that goes through ``refresh``; this stays as the limit for one that calls ``collect`` directly.
    if gate.is_due(epoch(now) - epoch(stamp), gate.floor(cfg, BUDGET)):
        return None
    return [dataclasses.replace(b) for b in bs]  # copies: the cache document must not be aliased


def _copy_section_status(previous: ServerSnapshot | None) -> dict[str, SectionStatus] | None:
    if previous is None or previous.section_status is None:
        return None
    return {name: dataclasses.replace(status) for name, status in previous.section_status.items()}


def _mark_section(
    snap: ServerSnapshot,
    section: str,
    attempted_at: datetime,
    error: str | None,
    *,
    answered: bool = False,
    seq: int | None = None,
) -> None:
    """Record one attempt on ``section``. ``answered``: the server replied, so an error here is this
    section's own (``parse``) and is counted; a failed connection is counted once, on the link.
    ``seq`` is the attempt number the claim gave this section, when there was a claim."""
    statuses = snap.section_status
    if statuses is None:
        statuses = snap.section_status = {}
    old = statuses.get(section)
    status = dataclasses.replace(old) if old is not None else SectionStatus()
    status.last_attempt_at = attempted_at
    status.error = error
    if seq is not None:
        status.attempt_seq = seq
    if error is None:
        status.last_success_at = attempted_at
        status.failures, status.failure_kind = 0, None
    elif answered:
        status.failures, status.failure_kind = status.failures + 1, FAIL_PARSE
    statuses[section] = status


def _link_failure(results: list[ssh.ProbeResult]) -> str | None:
    """Why the connection failed, for a server none of whose results is an answer."""
    if any(r.rc == 255 and "Permission denied" in r.stderr for r in results):
        return FAIL_AUTH
    if any(r.timed_out for r in results):
        return FAIL_TIMEOUT
    if any(r.rc == 255 or r.no_exec for r in results):
        return FAIL_TRANSPORT
    return None  # cancelled, or nothing was asked: no statement about the connection


def _mark_link(snap: ServerSnapshot, results: list[ssh.ProbeResult], attempted_at: datetime) -> None:
    """Record this run's connection outcome in ``snap.link``: a success clears the failure count, a
    failure of the same kind as the last one extends it, and a run that asked nothing leaves it alone."""
    if not results:
        return
    if snap.reachable:
        if snap.link is not None:  # nothing to clear on a server whose connection has never failed
            snap.link = SectionStatus(last_attempt_at=attempted_at, last_success_at=attempted_at)
        return
    kind = _link_failure(results)
    if kind is None:
        return
    old = snap.link or SectionStatus()
    network = {FAIL_TRANSPORT, FAIL_TIMEOUT}  # one streak: a refused connection and a hung one alternate freely
    same = old.failure_kind == kind or {old.failure_kind, kind} <= network
    snap.link = dataclasses.replace(
        old, last_attempt_at=attempted_at, error=snap.error, failures=old.failures + 1 if same else 1, failure_kind=kind
    )


def _merge_last_good(
    snap: ServerSnapshot,
    scope: set[str],
    previous: ServerSnapshot | None,
) -> ServerSnapshot:
    """Apply the same section-aware merge returned by the cache to this progressive row."""
    from .cache import merge_server

    if previous is not None:
        return merge_server(previous, snap, scope)
    # A failed first budget probe still carries its ERROR rows, which readers of cache schema 2 show.
    # Box data is different: cards and processes form one view, so never expose half of the pair.
    if snap.kind is Kind.BOX and snap.section_status is not None:
        box_sections = scope & {JOBS, GPUS}
        if any(snap.section_status.get(name) is not None and snap.section_status[name].error for name in box_sections):
            snap.gpus = []
            snap.capacity.gpus_total = snap.capacity.gpus_free = None
            snap.capacity.jobs_running = snap.capacity.jobs_pending = None
    return snap


def collect_one(
    cfg: ClusterConfig,
    scope: set[str],
    *,
    today: date | None = None,
    deadline_s: float = DEFAULT_DEADLINE_S,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    batch: bool = True,
    previous: ServerSnapshot | None = None,
    cancel_event: threading.Event | None = None,
    now: datetime | None = None,
    attempt_seq: Mapping[str, int] | None = None,
) -> ServerSnapshot:
    """Everything known about one server, or a ``reachable=False`` row that says why. Never raises.

    ``now`` is the attempt stamp. A gated run passes the instant of its claim, so the result carries
    exactly the stamp the claim wrote and the cache merge cannot take it for an older one.
    ``attempt_seq`` (section -> number) is the other half of that claim: the cache orders two results
    for a section by it, whatever their clocks said.
    """
    seqs = attempt_seq or {}
    started = time.monotonic()
    attempted_at = now or datetime.now(timezone.utc)
    snap = config.server_row(cfg)
    snap.probed_at = attempted_at
    snap.section_status = _copy_section_status(previous)
    snap.link = dataclasses.replace(previous.link) if previous is not None and previous.link is not None else None
    applicable = gate.applicable(cfg, scope)

    if cfg.error:
        snap.error = cfg.error
        snap.alerts.append(Alert("config", Severity.CRIT, f"{cfg.name}: config does not load — {cfg.error}"))
        snap.severity = Severity.CRIT
        snap.probe_ms = 0
        for section in applicable:
            _mark_section(snap, section, attempted_at, f"config does not load: {cfg.error}", seq=seqs.get(section))
        snap = _merge_last_good(snap, scope, previous)
        return snap

    if config.is_disabled(cfg):
        # Marked out of service: do not probe it at all, and say why rather than showing a timeout.
        snap.error = cfg.status_note or cfg.status
        snap.budgets = budget_probe.plan(cfg, today=today).budgets  # no command: the grants, with the reason as their note
        snap.alerts.append(Alert("disabled", Severity.INFO, f"{cfg.name}: {snap.error} — not probed"))
        snap.severity = Severity.INFO
        snap.probe_ms = 0
        for section in applicable:
            # The budget is answered here, from the file: the plan's rows replace the stored readings,
            # which would otherwise go on raising their alerts for a server nobody can use.
            error = None if section == BUDGET else f"disabled: {snap.error}"
            _mark_section(snap, section, attempted_at, error, seq=seqs.get(section))
        snap = _merge_last_good(snap, scope, previous)
        return snap

    # Decide the budget before any I/O: it may need no round-trip at all (nothing configured), or
    # it may be served from the cache, and either way the batched call must know whether to carry it.
    plan: budget_probe.BudgetPlan | None = None
    reused = False
    local_success: set[str] = set()
    if BUDGET in scope:
        cached_budgets = reusable_budgets(cfg, previous, attempted_at)
        if cached_budgets is not None:
            snap.budgets, reused = cached_budgets, True
            snap.unlisted_accounts = list(previous.unlisted_accounts or []) if previous is not None else []
        else:
            plan = budget_probe.plan(cfg, today=today)
            if plan.command is None:  # already answered (no probe configured, disabled, ...)
                snap.budgets, plan = plan.budgets, None
                local_success.add(BUDGET)

    dl = _Deadline(ends_at=started + deadline_s, per_probe=timeout_s)
    tags = _tags(applicable)
    results: list[ssh.ProbeResult] = []
    outcomes: dict[str, str | None] = {}
    try:
        nonce = batching.new_nonce()  # one per call: nothing a remote command prints can forge a marker or a row
        sections = _sections(cfg, scope, plan, previous.budgets if previous is not None else None, nonce=nonce)
        if batch:
            probed_results, outcomes = _probe_batched(cfg, sections, dl, snap, cancel_event, tags, nonce)
        else:
            probed_results, outcomes = _probe_serial(cfg, sections, dl, snap, cancel_event, tags)
        results += probed_results
        if cfg.kind is Kind.BOX:
            _box_capacity(snap)
    except AssertionError:
        # A broken invariant is a bug in this tool, not a site failure, so it is raised. (It is also
        # what the test suite's network guard raises, which must not be reported as "unreachable".)
        raise
    except Exception as exc:  # noqa: BLE001 — one bad host must never take the fleet view down
        snap.error = f"{type(exc).__name__}: {exc}"

    logical_errors: dict[str, str | None] = {}
    if cfg.kind is Kind.BOX:
        group_errors = [f"{name}: {outcomes[name]}" for name in ("cards", "procs") if outcomes.get(name) is not None]
        group_error = "; ".join(group_errors) if group_errors else None
        for section in applicable & {JOBS, GPUS}:
            logical_errors[section] = group_error
    else:
        if JOBS in applicable:
            logical_errors[JOBS] = outcomes.get("queue")
        if NODES in applicable:
            logical_errors[NODES] = outcomes.get("nodes")
    if BUDGET in applicable and not reused:
        logical_errors[BUDGET] = None if BUDGET in local_success else outcomes.get("budget")
    section_answered = any(error is None for error in outcomes.values())
    remote_answered = any(not r.timed_out and not r.cancelled and not r.no_exec and r.rc != 255 for r in results)
    for section, error in logical_errors.items():
        if error is None and section not in local_success:
            physical = ("cards", "procs") if cfg.kind is Kind.BOX and section in {JOBS, GPUS} else ()
            if physical and any(name not in outcomes for name in physical):
                error = "workstation probe did not complete both cards and processes"
            elif not physical:
                name = {JOBS: "queue", NODES: "nodes", BUDGET: "budget"}[section]
                if name not in outcomes:
                    error = "section was not attempted"
        _mark_section(snap, section, attempted_at, error, answered=section_answered or remote_answered, seq=seqs.get(section))

    snap.reachable = section_answered or remote_answered
    # A run that left out the server's primary section (`hpc budget`, `doctor --probe`) and only ran
    # out of time says the site's budget tool is slow, not that the host is down — ssh reports a dead
    # or refusing host itself (rc 255) well inside the probe timeout, and that stays a server failure.
    primary = {JOBS, GPUS} if cfg.kind is Kind.BOX else {JOBS}
    side_timeout = (
        not snap.reachable
        and not snap.error
        and previous is not None
        and not scope & primary
        and _link_failure(results) == FAIL_TIMEOUT
    )
    if (not results and reused and previous is not None) or side_timeout:
        # `hpc budget` twice inside the rate-limit window: nothing was asked, so nothing can be
        # concluded about reachability — carry over what the cached run found instead of inventing
        # an unreachable row for a server that answered seconds ago.
        snap.reachable, snap.error = previous.reachable, previous.error
    if side_timeout:
        for name, error in outcomes.items():
            if error is not None:
                _section_failed(snap, name, error, tags)
    if not snap.reachable and not snap.error:
        failed = next((r for r in results if not r.ok), None)
        # No probe at all is not an unreachable host: `hpc nodes` on a cluster with no
        # `node_overview:`, or `hpc budget` on a server with no probe configured, has nothing to
        # ask, and an "unreachable" row would be wrong.
        snap.error = failed.error_line if failed else "not probed (nothing in scope for this server)"
    if not snap.reachable and cfg.auth_hint and any("Permission denied" in r.stderr for r in results):
        # An auth denial on a site whose auth lapses by design (Vega's OTP-opened ControlMaster,
        # Deucalion's login certificate) is routine, and the raw OpenSSH line reads like a broken
        # key. The configured remedy leads — the terminal truncates this string — and the denial
        # stays behind it for debugging. A network failure keeps its own message.
        snap.error = f"{cfg.auth_hint} [{snap.error}]"
    # The connection's own outcome, where the probe gate looks for its backoff: a denied login must
    # hold back the next command whichever section that one asks for.
    if not side_timeout:  # the failure is on the section; the row's connection state stays as it was
        _mark_link(snap, results, attempted_at)
    snap.probe_ms = int((time.monotonic() - started) * 1000)
    snap = _merge_last_good(snap, scope, previous)
    history.attach([snap], now=attempted_at)  # burn rate per grant, read by the alerts and by every view
    derive_alerts(cfg, snap, probed=bool(results) and not side_timeout)
    return snap


# --------------------------------------------------------------------------- severity + alerts
def derive_alerts(cfg: ClusterConfig, snap: ServerSnapshot, *, probed: bool = True) -> None:
    """Attach the machine-readable reasons this server needs attention, and roll up its severity.

    Codes are stable: ``grant_ended`` ``grant_expiring`` ``budget_high`` ``disk_high``
    ``budget_runs_out`` ``budget_partial`` ``unlisted_account`` ``jobs_blocked`` ``jobs_no_estimate``
    ``unreachable`` ``disabled`` ``config`` ``probe_error``.
    """
    name = cfg.name

    if probed and not snap.reachable:
        snap.alerts.append(Alert("unreachable", Severity.WARN, f"{name}: unreachable — {snap.error or 'no answer'}"))

    for b in snap.budgets:  # every grant alerts on its own, under the name the budget table gives it
        grant = b.grant or b.account or "?"
        if b.grant_state == "expired":
            snap.alerts.append(Alert("grant_ended", Severity.CRIT, f"{name}: grant {grant} has ENDED — jobs will not start"))
        elif b.grant_state == "expiring":
            snap.alerts.append(
                Alert(
                    "grant_expiring",
                    Severity.WARN,
                    f"{name}: grant {grant} ends in {b.days_left}d — plan renewal + migration",
                )
            )

        snap.alerts.extend(_usage_alerts(name, b))

    # budget_partial: the budget probe answered for some accounts and not for these. The section did not
    # fail (that is ``probe_error``), so without this line a row showing an older reading looks current.
    budget_failed = bool((status := (snap.section_status or {}).get(BUDGET)) and status.error)
    unread = [b for b in snap.budgets if b.kind is BudgetKind.ERROR or (b.note or "").startswith(KEPT_NOTE)]
    if unread and not budget_failed:
        kept = sum(1 for b in unread if b.kind is not BudgetKind.ERROR)
        shown = (
            "the last reading is shown" if kept == len(unread) else "no earlier reading" if not kept else "older or no reading"
        )
        grants = ", ".join(b.grant or b.account or "?" for b in unread)
        snap.alerts.append(
            Alert(
                "budget_partial",
                Severity.WARN,
                f"{name}: budget not read for {len(unread)} of {len(snap.budgets)} grant(s) ({grants}) — {shown}",
            )
        )

    # unlisted_account: the site's tool printed an account the cluster file has no allocation for — most
    # likely a project granted since the cluster file was written, and invisible in every view until added.
    # It is something to act on (add the allocation), so it is a warning and not a note.
    for account in snap.unlisted_accounts or []:
        snap.alerts.append(
            Alert(
                "unlisted_account",
                Severity.WARN,
                f"{name}: the site reports account {account}, which the cluster file does not list — add it to the "
                "file's allocations (`hpc doctor` shows where the file is)",
            )
        )

    # A pending job SLURM will never schedule looks normal in squeue: on a dead association it waits
    # forever. Distinguish "the queue is busy" from "this job can never run"; only the latter is
    # worth interrupting for.
    blocked = [j for j in snap.jobs if j.blocked]
    pending = [j for j in snap.jobs if j.state == "PENDING"]
    if blocked:
        snap.alerts.append(
            Alert(
                "jobs_blocked",
                Severity.CRIT,
                f"{name}: {len(blocked)} job(s) blocked by {blocked[0].reason} — they cannot start until "
                f"someone acts, and will wait forever",
            )
        )
    else:
        # "No start estimate" means SLURM gave none — a partition's next-freeing-slot number is not
        # one (it says nothing about the user's job).
        # A job held back by the user's own throttle (an array's `%N` limit) is waiting on purpose:
        # no estimate is expected for it and there is nothing to look into.
        stuck = [j for j in pending if j.eta_kind is not EtaKind.ESTIMATE and slurm.reason_class(j.reason) != "self"]
        if stuck:
            snap.alerts.append(
                Alert(
                    "jobs_no_estimate",
                    Severity.INFO,
                    f"{name}: {len(stuck)} pending job(s) with no start estimate yet (queue reason: {stuck[0].reason or '-'})",
                )
            )

    snap.capacity.severity = _capacity_severity(snap)
    _roll_up(snap)


def _roll_up(snap: ServerSnapshot) -> None:
    snap.severity = worst(
        *(a.severity for a in snap.alerts),
        *(b.severity for b in snap.budgets),
        snap.capacity.severity,
        Severity.OK if snap.reachable else Severity.UNKNOWN,
    )


#: The alerts that follow from how much of a grant is used, and so change when other sites' usage is counted.
USAGE_ALERTS = ("budget_high", "budget_runs_out")


def _usage_alerts(name: str, b: Budget) -> list[Alert]:
    """``disk_high``, ``budget_high`` and ``budget_runs_out`` for one budget row, as it stands."""
    alerts: list[Alert] = []
    grant = b.grant or b.account or "?"
    if b.frac is not None and math.isfinite(b.frac) and b.frac >= budget_probe.HIGH_FRAC:  # a cache may hold inf
        tier = budget_probe.fraction_severity(b.kind, b.frac)  # the level the budget row has
        if b.kind is BudgetKind.DISK:
            alerts.append(Alert("disk_high", tier, f"{name}: disk {b.frac * 100:.0f}% full"))
        else:
            alerts.append(Alert("budget_high", tier, f"{name}: grant {grant} {b.frac * 100:.0f}% consumed"))
    # budget_runs_out: at the last week's rate the grant is empty before it ends (or, with no end
    # date, within two weeks; for a monthly quota, before the next refill and before it ends).
    # ``history.attach`` put the rate and the date on the row.
    if b.burn_per_day is not None and b.runs_out is not None and history.runs_out_early(b):
        alerts.append(
            Alert(
                "budget_runs_out",
                Severity.WARN,
                f"{name}: grant {grant} runs out on {b.runs_out.isoformat()} "
                f"at {b.burn_per_day:.4g} {b.unit or 'units'}/day (7-day rate)",
            )
        )
    return alerts


def settle(servers: Iterable[ServerSnapshot], *, now: datetime | None = None, history_path: Path | None = None) -> None:
    """What only the fleet as a whole can say, done on rows that were each probed alone. Every reader
    of a fleet runs it (``cache.load_cache``, ``refresh.run``), and running it again changes nothing.

    A grant that several sites draw on is one limit on one row and usage on all of them. This puts the
    other sites' usage on that row (``budget_probe.share_pools``), attaches the rate of the last week
    (``history.attach``, which adds the other sites' rates), and replaces the row's usage alerts and the
    server's severity, which ``derive_alerts`` could only work out from that site's own usage.
    """
    rows = list(servers)
    owners = budget_probe.share_pools(rows)
    history.attach(rows, now=now, path=history_path)
    for snap, b in owners:
        mine = f"{snap.name}: grant {b.grant or b.account or '?'} "
        fresh = _usage_alerts(snap.name, b)
        alerts: list[Alert] = []
        for alert in snap.alerts:
            if alert.code in USAGE_ALERTS and alert.message.startswith(mine):
                alerts.extend(fresh)  # in the place of the first one they replace
                fresh = []
            else:
                alerts.append(alert)
        snap.alerts = alerts + fresh
        _roll_up(snap)


def _capacity_severity(snap: ServerSnapshot) -> Severity:
    """OK when there is somewhere to run right now, WARN when the place is full."""
    if snap.kind is Kind.BOX and snap.gpus:
        total = sum(c.mem_total_mib or 0 for c in snap.gpus)
        used = sum(c.mem_used_mib or 0 for c in snap.gpus)
        if total:
            return Severity.OK if (total - used) > total * 0.25 else Severity.WARN
    if snap.capacity.gpus_total:
        return Severity.OK if snap.capacity.gpus_free else Severity.WARN
    return Severity.UNKNOWN


# --------------------------------------------------------------------------- fleet
def collect(
    configs: list[ClusterConfig],
    scope: set[str] | tuple[str, ...] = ALL_SECTIONS,
    *,
    today: date | None = None,
    deadline_s: float = DEFAULT_DEADLINE_S,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    batch: bool = True,
    previous: FleetSnapshot | None = None,
    scopes: Mapping[str, set[str]] | None = None,
    now: datetime | None = None,
    seqs: Mapping[str, Mapping[str, int]] | None = None,
    on_start: Callable[[list[str]], None] | None = None,
    on_result: Callable[[ServerSnapshot], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> FleetSnapshot:
    """Probe every configured server in parallel and return one snapshot.

    ``scope`` selects which sections to probe (``jobs`` ``nodes`` ``budget`` ``gpus``); a narrower
    scope means fewer ssh round-trips, and the sections left out simply stay at their defaults.

    ``scopes`` narrows that per server (name -> sections), which is how the probe gate's decisions
    arrive: a server it does not name, or names with nothing, is not probed and has no row in the
    result. ``now`` is the attempt stamp every row gets and ``seqs`` (name -> section -> number) the
    attempt numbers of the same claim (see ``collect_one``).

    ``previous`` is the cached snapshot. Budgets young enough are reused from it (see
    ``reusable_budgets``), and a section that fails in this run keeps its last good data and status
    (see ``cache.merge_server``).

    ``on_start`` gets the names of the servers about to be probed and ``on_result`` each row as its
    server finishes, both in the calling thread — what a caller needs to say who it is waiting for.
    The rows of the result keep the order of ``configs`` whatever order they finished in.
    ``cancel_event`` reaches every probe; an interrupt (Ctrl-C) sets it, so the running ssh calls are
    stopped at once and not waited out to the server deadline.
    """
    sections = set(scope)
    snapshot = FleetSnapshot(generated_at=now or datetime.now(timezone.utc), scope=sorted(sections))
    if scopes is not None:
        configs = [cfg for cfg in configs if scopes.get(cfg.name)]
    if not configs:
        return snapshot
    was = {s.name: s for s in previous.servers} if previous else {}

    def one(cfg: ClusterConfig) -> ServerSnapshot:
        return collect_one(
            cfg,
            sections if scopes is None else set(scopes[cfg.name]),
            today=today,
            deadline_s=deadline_s,
            timeout_s=timeout_s,
            batch=batch,
            previous=was.get(cfg.name),
            now=now,
            attempt_seq=seqs.get(cfg.name) if seqs is not None else None,
            cancel_event=cancel_event,
        )

    if on_start is not None:
        on_start([cfg.name for cfg in configs])
    rows: dict[int, ServerSnapshot] = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures: dict[Future[ServerSnapshot], int] = {}
        try:
            # Submitted inside the ``try``: an interrupt while the threads start stops the ones already running.
            for index, cfg in enumerate(configs):
                futures[pool.submit(one, cfg)] = index
            for future in as_completed(futures):
                row = rows[futures[future]] = future.result()
                if on_result is not None:
                    on_result(row)
        except KeyboardInterrupt:
            # Leaving the ``with`` waits for the workers; without this they would run to their deadline.
            if cancel_event is not None:
                cancel_event.set()
            for future in futures:
                future.cancel()
            raise
    snapshot.servers = [rows[index] for index in range(len(configs))]
    return snapshot
