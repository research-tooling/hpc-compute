"""The last snapshot, on disk: ``~/.local/state/compute/last.json``.

Four jobs, and the awkward parts of all four are here rather than in the collector:

* **Partial-scope merge.** ``hpc gpus`` probes only the workstations; the clusters in the file were
  not asked and must come back out of it exactly as they went in, ``probed_at`` included. So a run
  never writes its own snapshot over the file — it writes the previous file with the servers it
  actually probed replaced. Per-server ``probed_at`` is the authority on how old each row is, which
  is why the renderer labels staleness per row and not once per document.
* **The offline guard.** A laptop with the VPN down probes every server and reaches none. That
  result is correct and gets rendered, but it is worth nothing as a record: overwriting a good file
  with it would destroy the only copy of what the fleet looked like. So when a run reaches nothing
  and the previous file reached something, the data in the file is left alone. What the run does
  leave behind is that it tried: each section's ``last_attempt_at`` and error, because the probe
  gate counts attempts and the offline case must not be the one with no memory of them. (One
  consequence, accepted: a single-server run against a server that really is down does not record
  ``reachable=False`` in the cache. The live view still says it, the section errors are stored, and
  ``--cached`` still shows the row's real age.)
* **The claim.** ``claim`` stamps ``last_attempt_at`` for the sections the gate grants, under the
  write lock and before any ssh, so a run that overlaps this one reads the stamp and reuses the
  cache instead of probing the same login node a second time.
* **Atomic replacement.** Temporary file in the same directory, ``os.replace``. An ``hpc serve``
  or a concurrent read must never see half a document, and a crash mid-write must not leave one.

Reading is tolerant: a corrupt, truncated or older-schema file is simply ``None``, and
the caller probes live. A cache is an optimization; it is never allowed to be a failure mode.
"""

from __future__ import annotations

import dataclasses
import fcntl
import json
import os
import tempfile
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from . import config
from .model import (
    BUDGET,
    FAIL_AUTH,
    GPUS,
    JOBS,
    NODES,
    OUT_OF_SERVICE,
    READABLE_SCHEMA_VERSIONS,
    SCHEMA_VERSION,
    Alert,
    Budget,
    Capacity,
    FleetSnapshot,
    GpuCard,
    Kind,
    NodeRow,
    SectionStatus,
    ServerSnapshot,
    SlurmJob,
    applicable_sections,
    epoch,
)

if TYPE_CHECKING:
    from .config import ClusterConfig
    from .gate import Decision

#: Honored so a test (or a second fleet) can point the whole cache elsewhere.
STATE_ENV = "XDG_STATE_HOME"


def cache_path() -> Path:
    """Where the snapshot lives — ``$XDG_STATE_HOME/compute/last.json``, else under ``~/.local/state``."""
    root = os.environ.get(STATE_ENV)
    base = Path(root).expanduser() if root else Path.home() / ".local" / "state"
    return base / "compute" / "last.json"


# --------------------------------------------------------------------------- read
def load_cache(path: Path | None = None) -> FleetSnapshot | None:
    """The stored snapshot, or ``None`` for missing / unreadable / corrupt / wrong-schema."""
    p = path or cache_path()
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("schema_version") not in READABLE_SCHEMA_VERSIONS:
        return None
    from . import collect, history  # imported late: both take from this module

    try:
        snapshot = FleetSnapshot.from_json(doc)
        if not _well_formed(snapshot):
            return None
        # The burn rate is not in the file (see ``Budget.burn_per_day``); every reader gets it here, so a
        # ``--cached`` view and a row the gate held show the same projection as a row probed just now.
        # The same pass counts every site's usage on a grant several sites draw on.
        collect.settle(snapshot.servers, history_path=history.history_path(p))
    except Exception:  # noqa: BLE001 — a half-written or hand-edited file must read as "no cache"
        return None
    return snapshot


#: The list fields of a row and the type of their items: a file holding ``null`` or a string where a
#: list of these belongs decodes without complaint and fails later, in whichever view reads it.
_ROW_LISTS = {"budgets": Budget, "jobs": SlurmJob, "nodes": NodeRow, "gpus": GpuCard, "alerts": Alert}


def _well_formed(snapshot: FleetSnapshot) -> bool:
    """Whether every row of a decoded document is a server row whose lists hold what they should."""
    return isinstance(snapshot.servers, list) and all(
        isinstance(row, ServerSnapshot)
        and isinstance(row.capacity, Capacity)
        and isinstance(row.unlisted_accounts, list)
        and all(
            isinstance(items := getattr(row, name), list) and all(isinstance(item, kind) for item in items)
            for name, kind in _ROW_LISTS.items()
        )
        for row in snapshot.servers
    )


def subset(snapshot: FleetSnapshot, names: list[str]) -> FleetSnapshot:
    """The snapshot narrowed to ``names``, in that order — what ``--cached`` renders for a command
    whose scope is only part of the fleet (``hpc gpus``, ``hpc cluster-a``)."""
    by_name = {s.name: s for s in snapshot.servers}
    return FleetSnapshot(
        schema_version=snapshot.schema_version,
        generated_at=snapshot.generated_at,
        scope=list(snapshot.scope),
        servers=[by_name[n] for n in names if n in by_name],
    )


def age_s(snapshot: FleetSnapshot, now: datetime | None = None) -> float | None:
    """Age of the freshest row, in seconds — the headline "how old is this cache" number.

    The freshest and not the average: it answers "when did the user last look", and the rows that are older
    than it carry their own age suffix in the view.
    """
    stamps = [s.probed_at for s in snapshot.servers if s.probed_at is not None]
    if not stamps:
        stamps = [snapshot.generated_at] if snapshot.generated_at else []
    if not stamps:
        return None
    return epoch(now or datetime.now()) - max(epoch(stamp) for stamp in stamps)


# --------------------------------------------------------------------------- write
def reachable_count(snapshot: FleetSnapshot | None) -> int:
    return sum(1 for s in (snapshot.servers if snapshot else []) if s.reachable)


#: Which parts of a row each section is entitled to overwrite. ``capacity`` is split because its
#: counters come from different probes: the job counts from the queue (or, on a box, from the
#: processes), the GPU counts from sinfo (or from the cards), the node counts from sinfo alone.
_SLURM_OWNS = {JOBS: ("jobs", "cap_jobs"), NODES: ("nodes", "cap_gpus", "cap_nodes")}
_BOX_OWNS = {GPUS: ("gpus", "cap_jobs", "cap_gpus"), JOBS: ("gpus", "cap_jobs", "cap_gpus")}
_CAPACITY_FIELDS = {
    "cap_jobs": ("jobs_running", "jobs_pending"),
    "cap_gpus": ("gpus_free", "gpus_total"),
    "cap_nodes": ("nodes_total", "nodes_idle"),
}


def _applicable(server: ServerSnapshot, scope: set[str]) -> set[str]:
    """Requested sections that exist for this server kind."""
    return scope & applicable_sections(server.kind, node_table=server.node_partitions is not None)


def _seq_order(previous: SectionStatus | None, current: SectionStatus | None) -> int | None:
    """Which of two attempts on a section ``claim`` granted later: 1 ``current``, -1 ``previous``, 0
    the same one. ``None`` when either carries no attempt number (a row from before the field, a
    direct ``collect``, a test's hand-built row) — then the timestamps have to decide.

    The number is preferred because it is given out under the cache lock, in the order the attempts
    were made; a timestamp orders them wrongly whenever the clock was set back in between.
    """
    if previous is None or current is None or previous.attempt_seq <= 0 or current.attempt_seq <= 0:
        return None
    return (current.attempt_seq > previous.attempt_seq) - (current.attempt_seq < previous.attempt_seq)


def _status_is_newer(previous: SectionStatus | None, current: SectionStatus | None) -> bool:
    if current is None:
        return True  # a caller built a legacy row: preserve the pre-metadata merge behavior
    if previous is None:
        return True
    if order := _seq_order(previous, current):
        return order > 0
    if current.last_attempt_at is None:
        return previous.last_attempt_at is None
    return previous.last_attempt_at is None or epoch(current.last_attempt_at) >= epoch(previous.last_attempt_at)


def _section_succeeded(previous: SectionStatus | None, current: SectionStatus | None) -> bool:
    """Whether current owns replacement data, including the concurrent-result ordering guard."""
    if current is None:
        return True
    if current.error is not None or current.last_success_at is None:
        return False
    if not _status_is_newer(previous, current):
        return False
    if previous is None or previous.last_success_at is None or _seq_order(previous, current) == 1:
        return True
    return epoch(current.last_success_at) >= epoch(previous.last_success_at)


def _merge_status(previous: SectionStatus | None, current: SectionStatus | None) -> SectionStatus | None:
    """Keep the newest attempt/error and the newest success, which may come from different runs."""
    if current is None:
        return None
    if previous is None:
        return dataclasses.replace(current)
    if not _status_is_newer(previous, current):
        return dataclasses.replace(previous)
    merged = dataclasses.replace(current)
    if merged.error is None and merged.last_success_at is not None and _seq_order(previous, current) == 1:
        return merged  # the later attempt succeeded: its success is the newest, whatever the clocks say
    if previous.last_success_at is not None and (
        merged.last_success_at is None or epoch(previous.last_success_at) > epoch(merged.last_success_at)
    ):
        merged.last_success_at = previous.last_success_at
    return merged


def merge_server(previous: ServerSnapshot, current: ServerSnapshot, scope: set[str]) -> ServerSnapshot:
    """One row, refreshed where this run looked and carried over where it did not.

    Without this, ``hpc budget`` — which asks every server for its budget and nothing else —
    would replace every complete row with a budget-only row and delete the queue, the nodes and
    the cards from the cache. The row's ``probed_at`` is the fresh one, so a carried-over section can
    be older than the row's own label says; the budget, the one section with a standing reason to
    lag behind (a rate-limited site tool), carries its own ``probed_at`` for exactly that reason.
    """
    previous_status = previous.section_status or {}
    current_status = current.section_status or {}
    orders = [
        order
        for section in _applicable(current, scope)
        if (order := _seq_order(previous_status.get(section), current_status.get(section))) is not None
    ]
    if orders:
        # Attempt numbers settle it: the row is the older one only if every section it brings is.
        row_is_older = max(orders) < 0
    else:
        row_is_older = (
            current.probed_at is not None
            and previous.probed_at is not None
            and epoch(current.probed_at) < epoch(previous.probed_at)
        )
    merged = dataclasses.replace(previous if row_is_older else current)
    present = applicable_sections(current.kind, node_table=current.node_partitions is not None)
    table = _BOX_OWNS if current.kind is Kind.BOX else _SLURM_OWNS
    ownership: dict[str, set[str]] = {}
    produced = {"budgets"}  # the parts a section that exists on this server fills
    for section, parts in table.items():
        for part in parts:
            if section in present:
                produced.add(part)
            if section in scope:
                ownership.setdefault(part, set()).add(section)
    if BUDGET in scope:
        ownership["budgets"] = {BUDGET}

    def take_current(part: str, owners: set[str]) -> bool:
        if row_is_older:
            return False
        if not owners or not all(_section_succeeded(previous_status.get(s), current_status.get(s)) for s in owners):
            return False
        if current.kind is not Kind.BOX or part not in {"gpus", "cap_jobs", "cap_gpus"}:
            return True
        # Cards and processes jointly produce all three fields. A result requested as JOBS may race
        # a result requested as GPUS, so compare against both names' prior provenance: by attempt
        # number where both names carry one, else by the time of the last success.
        orders = [
            order
            for section in (JOBS, GPUS)
            if (order := _seq_order(previous_status.get(section), current_status.get(section))) is not None
        ]
        if len(orders) == 2:
            return min(orders) >= 0
        candidate = [current_status[s].last_success_at for s in owners if current_status.get(s) is not None]
        prior = [
            epoch(status.last_success_at)
            for section in (JOBS, GPUS)
            if (status := previous_status.get(section)) is not None and status.last_success_at is not None
        ]
        if not prior:
            return True
        return bool(candidate) and all(stamp is not None and epoch(stamp) >= max(prior) for stamp in candidate)

    def source(part: str) -> ServerSnapshot:
        """The row ``part`` is taken from. A part that no section of this server fills any more (the
        config dropped ``node_overview:``, a box became a cluster) takes the current, empty value
        instead of being carried over with no age."""
        if part not in produced or take_current(part, ownership.get(part, set())):
            return current
        return previous

    for part in ("jobs", "nodes", "gpus", "budgets"):
        setattr(merged, part, getattr(source(part), part))
    # Read by the budget probe, so it travels with the budgets: a run that reuses them keeps the list.
    merged.unlisted_accounts = list(source("budgets").unlisted_accounts or [])
    merged.capacity = dataclasses.replace(previous.capacity if row_is_older else current.capacity)
    for part, names in _CAPACITY_FIELDS.items():
        for field in names:
            setattr(merged.capacity, field, getattr(source(part).capacity, field))

    # The status of a section this server does not have goes with its data.
    statuses = {name: dataclasses.replace(status) for name, status in previous_status.items() if name in present}
    for section in _applicable(current, scope):
        status = current_status.get(section)
        if status is None:
            if not row_is_older:
                statuses.pop(section, None)  # a newer legacy caller makes the replacement data's age unknown
        else:
            merged_status = _merge_status(previous_status.get(section), status)
            if merged_status is not None:
                statuses[section] = merged_status
    merged.section_status = statuses or None
    # The connection state is merged like a section's: the newer attempt, and a row that has none
    # (one a caller built by hand, or a run that asked nothing) leaves the stored one in place.
    merged.link = _merge_link(previous.link, current.link)

    # The rest of the row describes one run. Where the other run's attempt on a section won, that
    # run's result is what the row shows for it, and an error the base run raised about it is stale.
    base = previous if row_is_older else current
    asked = _applicable(current, scope)

    def winner(section: str) -> ServerSnapshot:
        if section not in asked:
            return previous
        status = current_status.get(section)
        if status is None:
            return previous if row_is_older else current
        return current if _status_is_newer(previous_status.get(section), status) else previous

    connection = base
    if any(current_status.get(section) is not None for section in asked):
        connection = _connection_source({section: winner(section) for section in statuses}, base)
    merged.reachable, merged.error = connection.reachable, connection.error
    alerts = [
        a
        for a in base.alerts
        if not (a.code == "probe_error" and a.section is not None and winner(a.section) is not base)
        and not (a.code == "unreachable" and connection is not base)
    ]
    if connection is not base:
        alerts += [a for a in connection.alerts if a.code == "unreachable"]
    merged.alerts = alerts
    return merged


def _connection_source(winners: dict[str, ServerSnapshot], base: ServerSnapshot) -> ServerSnapshot:
    """The row whose ``reachable`` and ``error`` the merged row takes: the one that made the latest
    attempt among the sections whose status the merge kept from it (``winners``: section -> row).
    ``base`` on a tie, and when no kept status has a time to compare."""
    stamps = [
        (epoch(status.last_attempt_at), row is base, row)
        for section, row in winners.items()
        if (status := (row.section_status or {}).get(section)) is not None and status.last_attempt_at is not None
    ]
    return max(stamps, key=lambda item: item[:2])[2] if stamps else base


def _merge_link(previous: SectionStatus | None, current: SectionStatus | None) -> SectionStatus | None:
    if current is None:
        return dataclasses.replace(previous) if previous is not None else None
    return _merge_status(previous, current)


def merge(previous: FleetSnapshot | None, current: FleetSnapshot) -> FleetSnapshot:
    """The previous document with what this run measured written over it, and nothing else changed.

    Row order is rebuilt the way the fleet view reads: clusters first, then boxes, each alphabetical.
    Otherwise an ``hpc gpus`` run would leave the boxes wherever the merge happened to put them.
    """
    by_name: dict[str, ServerSnapshot] = {}
    if previous is not None:
        by_name.update({s.name: s for s in previous.servers})
    fresh = set(current.scope)
    for s in current.servers:
        was = by_name.get(s.name)
        if was is None:
            by_name[s.name] = s
        elif _never_probed(was):
            by_name[s.name] = _first_result(was, s, fresh)
        else:
            by_name[s.name] = merge_server(was, s, fresh)
    generated = [stamp for stamp in (previous.generated_at if previous else None, current.generated_at) if stamp is not None]
    return FleetSnapshot(
        schema_version=SCHEMA_VERSION,
        generated_at=max(generated, key=epoch) if generated else None,
        # What the document now contains, which is more than this run asked for once it has merged.
        scope=sorted(fresh | set(previous.scope if previous else [])),
        servers=sorted(by_name.values(), key=lambda s: (s.kind is Kind.BOX, s.name)),
    )


def replace_file(path: Path, fill: Callable[[TextIO], object]) -> None:
    """Replace ``path`` atomically with what ``fill`` writes into the file object it is given. The
    temporary file never survives a failure. Shared with ``history``, whose file sits beside this one."""
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fill(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)  # same directory, so this is a rename: readers see old or new, never half
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _make_state_dir(directory: Path) -> None:
    """Create the state directory private to the user (files in it are already 0600). A directory that
    exists is left as its owner set it up; only the missing last level is made 0700."""
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)


def write(snapshot: FleetSnapshot, path: Path | None = None) -> Path:
    """Replace the cache file atomically."""
    p = path or cache_path()
    _make_state_dir(p.parent)
    replace_file(p, lambda fh: json.dump(snapshot.to_json(), fh, ensure_ascii=False))
    return p


@contextmanager
def _write_lock(path: Path):
    """Serialize the read-merge-replace transaction across concurrent collectors."""
    _make_state_dir(path.parent)
    lock_path = path.with_name(f"{path.name}.lock")
    with lock_path.open("a+", encoding="utf-8") as lock:
        deadline = time.monotonic() + 2.0
        while True:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"timed out waiting for cache write lock {lock_path}")
                time.sleep(0.01)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _never_probed(row: ServerSnapshot) -> bool:
    """A row ``claim`` wrote for a server the file had never seen: stamps only, no data to keep."""
    return row.probed_at is None


def _first_result(claimed: ServerSnapshot, row: ServerSnapshot, scope: set[str]) -> ServerSnapshot:
    """The first stored result for a server only ``claim`` has written: ``row`` whole, since the claimed
    row holds no data, with the claimed row's section stamps merged in. A stamp on a section ``row``
    does not own belongs to another run still in flight, and the gate counts from it."""
    statuses = {name: dataclasses.replace(status) for name, status in (claimed.section_status or {}).items()}
    current_status = row.section_status or {}
    for section in _applicable(row, scope):
        merged = _merge_status(statuses.get(section), current_status.get(section))
        if merged is not None:
            statuses[section] = merged
    return dataclasses.replace(row, section_status=statuses or None)


def _placeholder(cfg: ClusterConfig) -> ServerSnapshot:
    return dataclasses.replace(config.server_row(cfg), error="first probe has not finished")


def lapsed_row(cfg: ClusterConfig, was: ServerSnapshot | None) -> ServerSnapshot:
    """The row of a server whose authentication is known, from this machine alone, to have lapsed.

    No login was sent, so nothing is stamped and no failure is counted: the row keeps its data and
    their ages and only says why nobody is asking — the configured ``auth_hint``, as an auth failure.
    """
    row = dataclasses.replace(was) if was is not None else _placeholder(cfg)
    link = dataclasses.replace(row.link) if row.link is not None else SectionStatus()
    link.error, link.failure_kind = cfg.auth_hint, FAIL_AUTH
    row.reachable, row.error, row.link = False, cfg.auth_hint, link
    return row


def claim(
    cfgs: Sequence[ClusterConfig],
    scope: set[str] | tuple[str, ...],
    decide: Callable[[ClusterConfig, ServerSnapshot | None, datetime], Decision],
    *,
    now: datetime | None = None,
    clock: Callable[[], datetime] | None = None,
    path: Path | None = None,
    on_lapsed: Callable[[ClusterConfig, ServerSnapshot | None], ServerSnapshot] = lapsed_row,
) -> tuple[FleetSnapshot | None, dict[str, Decision], datetime]:
    """Ask ``decide`` what each server may be probed for and record the answer before any ssh.

    One transaction under the write lock: read the file, decide per server from the row in it, set
    ``last_attempt_at = now`` on the granted sections and count their ``attempt_seq`` up by one,
    write. ``last_success_at``, ``error`` and all data are left alone, so until the result arrives
    every view shows what it showed before. Returns the snapshot as it was before the stamps (the
    ``previous`` a collector needs — with the stamps in it ``reusable_budgets`` would take the claim
    for a probe), the decision per server name, and the instant the claim was made at.

    A decision marked ``lapsed`` (the local precheck says a login cannot work) grants nothing and
    stamps nothing; the server's row is replaced by what ``on_lapsed`` makes of it, so that the file
    says why nobody is asking.

    That instant (``now`` when given, else ``clock()``) is read inside the lock and handed to
    ``decide``: two runs that start together would otherwise each carry a clock reading from before
    the lock, and the one that gets the lock second can hold the earlier reading — the first run's
    stamp is then in its future, which the gate reads as a stepped clock and grants.
    """
    p = path or cache_path()
    wanted = set(scope)
    with _write_lock(p):
        stamp = now or (clock() if clock is not None else datetime.now(timezone.utc))
        disk = load_cache(p)
        rows = {s.name: s for s in disk.servers} if disk is not None else {}
        decisions: dict[str, Decision] = {}
        changed = False
        for cfg in cfgs:
            was = rows.get(cfg.name)
            decision = decisions[cfg.name] = decide(cfg, was, stamp)
            # What the gate granted: the sections in ``scope`` that are due, and on a workstation the
            # other half of the cards-and-processes pair, which the same probe refreshes.
            granted = decision.probe & (wanted | {JOBS, GPUS} if cfg.kind is Kind.BOX else wanted)
            if decision.lapsed:
                # Held because a login cannot work: the stored row says so, for every view that reads it.
                row = on_lapsed(cfg, was)
                if row != was:
                    rows[cfg.name], changed = row, True
                continue
            if not granted:
                continue
            row = dataclasses.replace(was) if was is not None else _placeholder(cfg)
            statuses = {name: dataclasses.replace(status) for name, status in (row.section_status or {}).items()}
            for section in granted:
                status = statuses.setdefault(section, SectionStatus())
                status.last_attempt_at = stamp
                status.attempt_seq += 1
                decision.seq[section] = status.attempt_seq  # the collector writes it into the result
            row.section_status = statuses
            rows[cfg.name] = row
        if changed or any(decision.seq for decision in decisions.values()):
            claimed = FleetSnapshot(
                schema_version=SCHEMA_VERSION,
                generated_at=disk.generated_at if disk is not None else None,
                scope=list(disk.scope) if disk is not None else [],
                servers=sorted(rows.values(), key=lambda s: (s.kind is Kind.BOX, s.name)),
            )
            write(claimed, p)
    return disk, decisions, stamp


def _keep_attempts(previous: FleetSnapshot, partials: Sequence[FleetSnapshot]) -> FleetSnapshot | None:
    """``previous`` with only the section status of an all-unreachable run merged in, or ``None`` when
    that changes nothing (legacy rows without ``section_status`` have no attempt to record)."""
    rows = {s.name: s for s in previous.servers}
    changed = False
    for partial in partials:
        scope = set(partial.scope)
        for current in partial.servers:
            was = rows.get(current.name)
            if was is None or current.section_status is None:
                continue
            if _never_probed(was):  # only a claim so far: there is no data here to protect
                rows[current.name], changed = _first_result(was, current, scope), True
                continue
            statuses = {name: dataclasses.replace(status) for name, status in (was.section_status or {}).items()}
            for section in _applicable(current, scope):
                status = current.section_status.get(section)
                merged = _merge_status(statuses.get(section), status)
                if merged is not None and merged != statuses.get(section):
                    statuses[section], changed = merged, True
            # A connection that failed is an attempt too, and the one the backoff is counted from.
            link = _merge_link(was.link, current.link)
            changed = changed or link != was.link
            rows[current.name] = dataclasses.replace(was, section_status=statuses or None, link=link)
    if not changed:
        return None
    return FleetSnapshot(
        schema_version=SCHEMA_VERSION,
        generated_at=previous.generated_at,
        scope=list(previous.scope),
        servers=[rows[s.name] for s in previous.servers],
    )


def store_all(
    partials: Sequence[FleetSnapshot],
    *,
    path: Path | None = None,
    derive: Callable[[ServerSnapshot], ServerSnapshot] | None = None,
) -> bool:
    """Merge several partial snapshots into the cache in one lock and one write.

    Each partial carries its own ``scope``, and ``merge`` applies that scope to every row in it. A
    gated run is granted different sections on different servers, so it arrives here as one partial
    per distinct scope. ``False`` when the offline guard held the data back; the attempts of such a
    run are still written.

    A merged row can hold parts from different runs, so the alerts and severity one run derived may
    not describe it. ``derive`` (``refresh.rederive`` with the server's config) is applied to every
    row the partials touched before the write; this module has no configs to do it itself.

    The document the partials are merged into is read from disk inside the lock, never taken from
    the caller: a probe run takes seconds, and whatever landed in the file meanwhile is newer data
    for the servers this run did not touch.
    """
    if not partials:
        return False
    p = path or cache_path()

    def rows(partial: FleetSnapshot, out_of_service: bool) -> FleetSnapshot:
        servers = [row for row in partial.servers if (row.status in OUT_OF_SERVICE) is out_of_service]
        return dataclasses.replace(partial, servers=servers)

    def merged_into(document: FleetSnapshot | None, parts: Sequence[FleetSnapshot]) -> FleetSnapshot:
        merged = document
        for partial in parts:
            merged = merge(merged, partial)
        if derive is not None:
            touched = {row.name for partial in parts for row in partial.servers}
            merged.servers = [derive(row) if row.name in touched else row for row in merged.servers]
        return merged

    # A server marked out of service is answered from its file, not over the network: its row says
    # nothing about whether this machine is offline, and is stored whatever the guard decides.
    local = [part for partial in partials if (part := rows(partial, True)).servers]
    remote = [rows(partial, False) for partial in partials]
    with _write_lock(p):
        disk = load_cache(p)
        offline = sum(reachable_count(partial) for partial in remote) == 0 and reachable_count(disk) >= 1
        if offline and any(partial.servers for partial in remote):
            kept = _keep_attempts(disk, remote) if disk is not None else None
            if local:
                write(merged_into(kept or disk, local), p)
            elif kept is not None:
                write(kept, p)
            return False
        if offline and not local:
            return False
        write(merged_into(disk, partials), p)
        return True


def store(
    snapshot: FleetSnapshot,
    *,
    path: Path | None = None,
    derive: Callable[[ServerSnapshot], ServerSnapshot] | None = None,
) -> bool:
    """Merge this run into the cache and write it. ``False`` when the offline guard held it back."""
    return store_all([snapshot], path=path, derive=derive)
