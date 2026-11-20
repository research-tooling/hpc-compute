"""Typed fleet snapshot — the one data shape every renderer reads.

The rule this module exists for: nothing here is formatted for a human. No ANSI escapes, no
color, no pre-rendered strings like "3.2 GiB" or "2d 4h", no padding. Only raw values (ints,
floats, ISO dates) plus a ``Severity`` enum that the collector computes once.
The terminal renderer, the HTML renderer and ``--json`` then read the same numbers and the
same enum, so the three views cannot disagree about what is critical. Everything that turns a
number into text lives under ``render/``.

Serialization: ``to_json()`` / ``from_json()`` round-trip through plain dicts — snake_case
keys, ISO-8601 for ``date``/``datetime``, enums as their string values, and every key always
emitted (never dropped when ``None``) so a consumer can rely on the shape; the one exception is a
field marked derived (``Budget.burn_per_day``/``runs_out``), which is never written. The same document
feeds ``--json``, the on-disk cache and ``hpc serve``; ``schema_version`` is bumped
whenever an existing field changes meaning.
"""

from __future__ import annotations

import types
import typing
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from datetime import date, datetime
from enum import StrEnum

#: 3: timestamps are written timezone-aware (UTC). A schema-2 document holds naive local time; such values
#: are still read and are never rewritten, so any two stamps are compared through ``epoch``.
SCHEMA_VERSION = 3
#: The documents ``cache.load_cache`` accepts.
READABLE_SCHEMA_VERSIONS = (2, SCHEMA_VERSION)

#: The sections a run can ask for — the vocabulary of ``FleetSnapshot.scope``, and therefore part of
#: the document rather than of the collector: whoever reads a snapshot back (the cache, ``serve``)
#: has to know which parts of it were actually refreshed.
JOBS, NODES, BUDGET, GPUS = "jobs", "nodes", "budget", "gpus"
#: All of them: what the default view asks for.
ALL_SECTIONS = (JOBS, NODES, BUDGET, GPUS)

#: ``status:`` values of a server marked as one the user currently cannot reach at all. It is not probed,
#: and every view shows it as configuration, not as a failure.
OUT_OF_SERVICE = ("access_expired", "disabled")

#: Why an attempt failed — the vocabulary of ``SectionStatus.failure_kind``. The first three belong to
#: the connection (``ServerSnapshot.link``) and are what the probe gate backs off on: a denied login,
#: a connection that was not made, a call that did not come back in time. ``parse`` belongs to one
#: section: the server answered and that part of the answer was unusable.
FAIL_AUTH, FAIL_TRANSPORT, FAIL_TIMEOUT, FAIL_PARSE = "auth", "transport", "timeout", "parse"


class Severity(StrEnum):
    """How much attention a row deserves. Computed once, in the collector."""

    OK = "ok"
    INFO = "info"
    WARN = "warn"
    CRIT = "crit"
    UNKNOWN = "unknown"


class Kind(StrEnum):
    """What a server is: a SLURM cluster, or an interactive GPU box with no scheduler."""

    SLURM = "slurm"
    BOX = "box"


def applicable_sections(kind: Kind, *, node_table: bool) -> frozenset[str]:
    """The sections that exist on a server: jobs and budget everywhere, the cards on a box, and on a
    cluster the per-node table when it opted in (``node_table``). The gate, the collector, the cache
    merge and the watch scheduler all ask here, so they cannot disagree about what a server has."""
    if kind is Kind.BOX:
        return frozenset({JOBS, BUDGET, GPUS})
    return frozenset({JOBS, BUDGET, NODES}) if node_table else frozenset({JOBS, BUDGET})


class EtaKind(StrEnum):
    """Where a pending job's start estimate came from — the scheduler, the tool's own queue-position
    arithmetic, or nowhere at all."""

    ESTIMATE = "estimate"
    SLOT = "slot"
    NONE = "none"


class BudgetKind(StrEnum):
    """Which kind of limit a server actually has. Sites differ: metered node-hours, a fairshare
    factor, plain disk headroom, or an unparsed blob from the site's own tool."""

    QUOTA = "quota"
    #: Used only: the grant draws on another cluster's pool (``Budget.pool``) and has no limit of its own.
    POOLED = "pooled"
    FAIRSHARE = "fairshare"
    DISK = "disk"
    RAW = "raw"
    NONE = "none"
    ERROR = "error"


def epoch(stamp: datetime) -> float:
    """Seconds since the Unix epoch — the one way two snapshot timestamps are compared or subtracted.

    New stamps are aware UTC. A naive stamp is a legacy (schema 2) one and is read as local time,
    which is what it was written as. Comparing the datetimes directly raises ``TypeError`` on a mixed
    pair, and orders two naive ones wrongly across a clock change.
    """
    return stamp.timestamp()


# --------------------------------------------------------------------------- (de)serialization
#: Field metadata for a value computed from other state when a snapshot is assembled: ``to_json``
#: leaves it out (of the cache and of ``--json`` alike) and ``from_json`` gives it its default.
_DERIVED = {"stored": False}


def _encode(value: object) -> object:
    """Recursively turn dataclasses/enums/dates into JSON-safe primitives."""
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, datetime):  # before `date`: datetime is a subclass of date
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _encode(getattr(value, f.name)) for f in fields(value) if f.metadata.get("stored", True)}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _encode(v) for k, v in value.items()}
    return value


def _unwrap_optional(tp: object) -> object:
    """``X | None`` -> ``X``; anything else is returned unchanged."""
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return tp


def _decode(tp: object, value: object) -> object:
    """Rebuild a value of annotated type ``tp`` from its JSON form."""
    tp = _unwrap_optional(tp)
    if value is None:
        return None
    origin = typing.get_origin(tp)
    if origin in (list, tuple):
        args = typing.get_args(tp) or (typing.Any,)
        return [_decode(args[0], v) for v in value]  # type: ignore[union-attr]
    if origin is dict:
        args = typing.get_args(tp) or (str, typing.Any)
        return {k: _decode(args[1], v) for k, v in value.items()}  # type: ignore[union-attr]
    if isinstance(tp, type):
        if is_dataclass(tp):
            hints = typing.get_type_hints(tp)
            # A key the document does not have is a field added after it was written: its default
            # or default factory applies. A field with neither reads as ``None``.
            return tp(
                **{
                    f.name: _decode(hints[f.name], value.get(f.name))  # type: ignore[union-attr]
                    for f in fields(tp)
                    if f.name in value or (f.default is MISSING and f.default_factory is MISSING)  # type: ignore[operator]
                }
            )
        if issubclass(tp, StrEnum):
            return tp(value)
        if tp is datetime:
            return datetime.fromisoformat(str(value))
        if tp is date:
            return date.fromisoformat(str(value))
    return value


class _Json:
    """Mixin giving every snapshot dataclass a symmetric dict round-trip."""

    __slots__ = ()

    def to_json(self) -> dict:
        return _encode(self)  # type: ignore[return-value]

    @classmethod
    def from_json(cls, data: dict):
        return _decode(cls, data)


# --------------------------------------------------------------------------- leaf rows
@dataclass(slots=True)
class GpuProc(_Json):
    """One process holding memory on a GPU (``nvidia-smi`` compute-apps view)."""

    pid: int
    user: str = ""
    mem_mib: int | None = None
    command: str = ""
    gpu_index: int | None = None
    elapsed_s: int | None = None
    #: The probe reports every user's process (on a shared box, whether a card is free depends on who
    #: else is on it), but runs the extra ps calls that fetch age and command line only for the user's
    #: own — so ``command``/``elapsed_s`` are empty on other people's rows.
    mine: bool = True


@dataclass(slots=True)
class GpuCard(_Json):
    """One physical GPU on an interactive box."""

    index: int
    #: The card's model. No probe asks for it yet, so it is always empty; the key is part of the document.
    name: str = ""
    mem_used_mib: int | None = None
    mem_total_mib: int | None = None
    util_pct: int | None = None
    procs: list[GpuProc] = field(default_factory=list)
    severity: Severity = Severity.UNKNOWN


@dataclass(slots=True)
class SlurmJob(_Json):
    """One queue entry. ``eta_*`` and ``queue_*`` are only meaningful while pending."""

    job_id: str
    name: str = ""
    user: str = ""
    account: str | None = None
    partition: str = ""
    state: str = ""
    nodes: int = 1
    gpus: int | None = None
    cpus: int | None = None
    nodelist: str = ""
    reason: str = ""
    elapsed_s: int | None = None
    time_limit_s: int | None = None
    start_time: datetime | None = None
    eta_kind: EtaKind = EtaKind.NONE
    eta_s: int | None = None
    queue_rank: int | None = None
    queue_depth: int | None = None
    blocked: bool = False
    mine: bool = True
    severity: Severity = Severity.UNKNOWN


@dataclass(slots=True)
class NodeRow(_Json):
    """Occupancy of a single compute node (only collected for opted-in partitions)."""

    node: str
    #: Not filled by the node probe, and neither are the two memory fields below: ``sinfo`` is not
    #: asked for them (asked for the partition, it would list a node once per partition it is in).
    partition: str = ""
    state: str = ""
    gpu_type: str = ""  # sinfo's GRES type token, e.g. "h200" — "4/8 h200" is what makes a row readable
    gpus_total: int = 0
    gpus_used: int = 0
    cpus_total: int = 0
    cpus_used: int = 0
    mem_total_mib: int | None = None
    mem_used_mib: int | None = None
    users: list[str] = field(default_factory=list)
    severity: Severity = Severity.UNKNOWN


@dataclass(slots=True)
class Budget(_Json):
    """What is left to spend here, plus how long the grant behind it lives.

    ``kind`` says how to read the rest: QUOTA uses used/limit/unit/frac, POOLED uses used/unit/pool, FAIRSHARE uses
    ``fairshare`` (0..1, not hours), DISK uses used/limit in bytes, RAW carries the site
    tool's own output verbatim because no probe was configured to parse it.
    """

    kind: BudgetKind = BudgetKind.NONE
    #: Name of the allocation this budget is reported for (the YAML key under ``allocations:``),
    #: which is what the fleet views label the row with — a grant is remembered by its name
    #: ("proj-1"), while ``account`` is the string SLURM bills.
    grant: str | None = None
    account: str | None = None
    used: float | None = None
    limit: float | None = None
    #: POOLED only: the cluster whose allocation holds the limit this one draws on.
    pool: str | None = None
    #: QUOTA only, on a grant other sites draw on: what those sites have used, summed whenever the fleet
    #: is put together (``collect.settle``). ``used`` stays this site's own reading; ``frac`` and
    #: everything shown as remaining count both. ``None`` when no site draws on the grant.
    pool_used: float | None = None
    #: DISK only: bytes the filesystem reports as available. Not ``limit - used``: ext4 reserves
    #: ~5% for root, so the difference overstates what a user can write.
    free: float | None = None
    unit: str | None = None
    frac: float | None = None
    fairshare: float | None = None
    ends: date | None = None
    days_left: int | None = None
    grant_state: str | None = None
    #: ``monthly`` when the site refills ``limit`` on the first of each month: ``used`` and ``frac``
    #: are then this month's, while ``ends`` is still the day the grant itself stops.
    resets: str | None = None
    #: The allocation marked ``current: true`` in the YAML — the account a job is submitted to by
    #: default, and the grant the overview's REMAINING cell reports on a multi-grant cluster.
    current: bool = False
    raw: str | None = None
    note: str | None = None
    #: When this budget was last actually asked for. Separate from ``ServerSnapshot.probed_at``
    #: because it can lag behind it: several sites rate-limit their quota tool, so a run
    #: within ``budget_min_interval`` reuses the cached budget while everything else is refreshed.
    probed_at: datetime | None = None
    severity: Severity = Severity.UNKNOWN
    #: QUOTA only, and derived: ``unit`` spent per day over the last week of ``budget_history.jsonl``
    #: and the day ``limit`` is reached at that rate (``history.attach`` fills both when a snapshot is
    #: collected or read from the cache). Not stored and not part of the document — the history file
    #: is the record, and a rate written into the cache would outlive the readings behind it.
    burn_per_day: float | None = field(default=None, compare=False, metadata=_DERIVED)
    runs_out: date | None = field(default=None, compare=False, metadata=_DERIVED)

    @property
    def spent(self) -> float | None:
        """What is gone from the grant: this site's ``used`` plus, where other sites draw on it, theirs."""
        return None if self.used is None else self.used + (self.pool_used or 0.0)


@dataclass(slots=True)
class Capacity(_Json):
    """Headline "is there room right now" counters for one server."""

    gpus_total: int | None = None
    gpus_free: int | None = None
    nodes_total: int | None = None
    nodes_idle: int | None = None
    jobs_running: int | None = None
    jobs_pending: int | None = None
    severity: Severity = Severity.UNKNOWN


@dataclass(slots=True)
class Alert(_Json):
    """A machine-readable reason a server needs attention. ``code`` is stable; ``message`` is not."""

    code: str
    severity: Severity = Severity.WARN
    message: str = ""
    #: The section a ``probe_error`` is about (``jobs``, ``nodes``, ``budget``, ``gpus``), so a cache
    #: merge that keeps another run's result for that section can drop it. ``None`` for every other code.
    section: str | None = None


@dataclass(slots=True)
class SectionStatus(_Json):
    """Freshness and failure state for one independently collected section.

    ``last_attempt_at`` advances on success or failure. ``last_success_at`` advances only after the
    section has been parsed completely, so a consumer can keep showing the last good values while
    also reporting the latest error. Legacy schema-2 documents omit ``section_status`` entirely;
    that decodes as ``None`` and means the section ages are unknown.

    The same shape describes the connection itself (``ServerSnapshot.link``).
    """

    last_attempt_at: datetime | None = None
    last_success_at: datetime | None = None
    error: str | None = None
    #: Consecutive failed attempts; a success sets it back to 0.
    failures: int = 0
    #: One of the ``FAIL_*`` names while the latest attempt is a failure, else ``None``.
    failure_kind: str | None = None
    #: Counts the attempts ``cache.claim`` granted (0: never claimed, e.g. a direct ``collect``). It
    #: orders two results for one section without reading a clock; it is not part of what a status
    #: says, so two statuses that differ only here compare equal.
    attempt_seq: int = field(default=0, compare=False)


# --------------------------------------------------------------------------- containers
@dataclass(slots=True)
class ServerSnapshot(_Json):
    """Everything known about one server at one moment.

    ``probed_at`` is per-server on purpose: a partial-scope run (say ``hpc gpus``) refreshes
    some servers and leaves the others' timestamps alone, so staleness is never fleet-wide.
    """

    name: str
    kind: Kind = Kind.SLURM
    label: str | None = None
    #: Where the data came from, carried so a view can say it ("● gpubox  (gpubox)") without reopening
    #: the config. ``local`` means "this machine", and then there is no alias.
    ssh: str | None = None
    local: bool = False
    #: How time is billed here, verbatim from the config — a footnote under the budget table.
    accounting: str | None = None
    #: Partitions the per-node table was scoped to: ``None`` = the cluster opts out of node data,
    #: ``[]`` = every partition, otherwise the names asked for.
    node_partitions: list[str] | None = None
    reachable: bool = False
    probed_at: datetime | None = None
    probe_ms: int | None = None
    status: str | None = None
    status_note: str | None = None
    error: str | None = None
    capacity: Capacity = field(default_factory=Capacity)
    #: One entry per allocation in the cluster YAML (all of them — a multi-grant cluster reports
    #: every account). Always at least one element; boxes and probe-less clusters carry a single
    #: DISK/RAW/NONE entry.
    budgets: list[Budget] = field(default_factory=lambda: [Budget()])
    #: Accounts the budget probe reported that the cluster file's ``allocations:`` does not list — a
    #: project granted since the file was written. Part of the budget section: refreshed and carried
    #: over with ``budgets``.
    unlisted_accounts: list[str] = field(default_factory=list)
    jobs: list[SlurmJob] = field(default_factory=list)
    nodes: list[NodeRow] = field(default_factory=list)
    gpus: list[GpuCard] = field(default_factory=list)
    section_status: dict[str, SectionStatus] | None = None
    #: The connection to the server, kept apart from the sections because a denied login or a refused
    #: connection fails all of them at once: whichever section is asked next must see that failure.
    #: ``None`` as long as no connection to the server has failed (and on rows written without the field).
    link: SectionStatus | None = None
    alerts: list[Alert] = field(default_factory=list)
    severity: Severity = Severity.UNKNOWN


@dataclass(slots=True)
class FleetSnapshot(_Json):
    """The whole document: what was asked for (``scope``) and what came back (``servers``)."""

    schema_version: int = SCHEMA_VERSION
    generated_at: datetime | None = None
    scope: list[str] = field(default_factory=list)
    servers: list[ServerSnapshot] = field(default_factory=list)


# --------------------------------------------------------------------------- freshness
#: A section whose last success is older than this is stale. The queue, the nodes and the cards
#: change by the minute; a budget moves slowly and several sites rate-limit the tool that reports it.
#: The budget threshold is above the 780 s a general pass leaves a budget alone
#: (``config.BUDGET_INTERVAL_S``) and the 15 minutes between two snapshot timer runs, so a budget on
#: its normal cycle does not read as stale.
FAST_STALE_AFTER_S = 120
BUDGET_STALE_AFTER_S = 1800


class Freshness(StrEnum):
    """How far one section of one row can be trusted right now. Only ``CURRENT`` values are live;
    every other state with an age is the last good observation, kept and labeled."""

    CURRENT = "current"
    STALE = "stale"
    #: The latest attempt failed; the values shown are from the last success.
    FAILED = "failed"
    #: The server did not answer; ``age_s`` is ``None`` when nothing was ever read from it.
    OFFLINE = "offline"
    #: Attempted, never successfully; for the budget, also never asked.
    NEVER = "never"
    #: No section metadata (a schema-2 row written before ``section_status`` existed).
    UNKNOWN = "unknown"
    NOT_CONFIGURED = "not_configured"


def stale_after_s(section: str) -> int:
    return BUDGET_STALE_AFTER_S if section == BUDGET else FAST_STALE_AFTER_S


def freshness(server: ServerSnapshot, section: str, now: datetime) -> tuple[Freshness, int | None]:
    """The state of ``section`` on ``server`` and the age of its last success in whole seconds.

    Unlike ``Severity`` this depends on the clock, so it is computed when a view is drawn and never
    stored. The terminal, HTML and watch views and ``--json`` all call this one function and only
    differ in how they word the result.
    """
    status = (server.section_status or {}).get(section)
    failed = status is not None and bool(status.error)
    # A row with section metadata and none for this section was never asked for it (a run that asked
    # only for the GPUs); its budget is the empty placeholder of a new row, not "no probe configured".
    never_asked = status is None and server.section_status is not None
    if section == NODES and server.node_partitions is None:
        return Freshness.NOT_CONFIGURED, None
    if section == BUDGET and never_asked:
        return Freshness.NEVER, None
    if section == BUDGET and not failed and not any(b.kind is not BudgetKind.NONE for b in server.budgets):
        return Freshness.NOT_CONFIGURED, None
    if status is None:
        return Freshness.UNKNOWN, None
    success = status.last_success_at
    age_s = max(0, int(epoch(now) - epoch(success))) if success is not None else None
    if not server.reachable:
        return Freshness.OFFLINE, age_s
    if age_s is None:
        return Freshness.NEVER, None
    if failed:
        return Freshness.FAILED, age_s
    if age_s > stale_after_s(section):
        return Freshness.STALE, age_s
    return Freshness.CURRENT, age_s
