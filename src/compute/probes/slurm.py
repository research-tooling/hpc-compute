"""SLURM probes: one queue round-trip, one node round-trip, and pure parsers for both.

The node command is one ``sinfo -O`` line; the queue command is one ``squeue`` call whose output the
parser splits client-side. Everything that turns their output into numbers lives here as a pure
function, so the ETA / queue-rank / blocked-job logic, which encodes how SLURM sites behave, is
testable from a recorded fixture without a network.

What comes out is ``model.SlurmJob`` / ``model.NodeRow``: raw numbers and enums, never a rendered
string. In particular the three ETA cases are an enum, not three differently-colored strings:

* ``ESTIMATE`` — SLURM's own backfill start time. A prediction, and it moves.
* ``SLOT`` — no scheduler estimate; what is reported instead is when the partition's first occupied
  slot is due to free. That is a property of the partition, not a bound on the job's start (a
  running job can exit early, and priority may hand the slot to somebody else).
* ``NONE`` — neither. On a dead association this is what "waits forever" looks like.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from ..model import EtaKind, NodeRow, Severity, SlurmJob
from . import FIRST_IN_PIPE

# --------------------------------------------------------------------------- command strings
# One round-trip and one scheduler RPC for everything the queue view needs:
#   1. the cluster's own clock, so a start-time estimate can be turned into "in 2h15m" without
#      guessing the site's timezone (squeue prints local wall-clock; the machine running `hpc` is often elsewhere);
#   2. the remote user name, so the user's jobs can be picked out of the list client-side;
#   3. every job on the cluster in squeue's default states (all active ones: PENDING, RUNNING,
#      SUSPENDED, COMPLETING, CONFIGURING, ...). The parser derives three things from that one list:
#        - the user's jobs (rows whose %u is the user from 2), with SLURM's backfill start estimate
#          (%S) and priority (%Q);
#        - the priority of every pending job per partition, which is what makes a queue position
#          computable: SLURM has no "you are Nth in line" field, so the parser ranks by priority;
#        - when currently-running jobs are due to end (%e), per partition. Some sites never compute
#          a start estimate at all (some answer StartTime=Unknown even to `squeue --start`), and
#          there a bound can still be given: a pending job cannot start before the first occupied
#          slot frees.
# The job name (%j) is free text and comes last: the parser splits on the first 13 pipes only, so a
# `|` inside a name cannot shift the other fields. A name may also hold a NEWLINE, and squeue prints
# it raw, so a name can carry what looks like further rows. Every row therefore ends in a per-call
# nonce (`|<nonce>`, after %j) that a job name cannot contain, because nobody could know it when the
# job was named: a row is the lines up to the one that ends in the terminator. The nonce must also
# stay out of every command line on the login node (another user can read `/proc/<pid>/cmdline` and
# would then name a job with it), so squeue gets its format from the environment (`SQUEUE_FORMAT`,
# the documented equivalent of `-o`; `/proc/<pid>/environ` is private to the owner) and the script
# itself reaches the shell on stdin (`ssh.REMOTE_COMMAND`). SQUEUE_FORMAT2 (`-O`) is unset so it
# cannot take precedence.
QUEUE_FORMAT = "%i|%T|%M|%D|%R|%S|%Q|%P|%a|%u|%l|%b|%e|%j"
_QUEUE_FIELDS = ("id", "state", "time", "nodes", "reason", "start", "prio", "part")
_QUEUE_FIELDS += ("account", "user", "limit", "gres", "end", "name")
#: What ``date +%Y-%m-%dT%H:%M:%S`` prints.
_CLOCK = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")


def queue_command(nonce: str) -> str:
    """The queue probe, every row ending in ``|<nonce>`` (``batch.new_nonce()``, one per call)."""
    if not re.fullmatch(r"[0-9a-f]{8,64}", nonce):
        raise ValueError("nonce must be 8-64 lower-case hex digits (see batch.new_nonce)")
    return (
        "date +%Y-%m-%dT%H:%M:%S; _compute_queue_date=$?; echo @@ME; "
        "id -un; _compute_queue_me=$?; echo @@ALL; "
        f"unset SQUEUE_FORMAT2; SQUEUE_FORMAT='{QUEUE_FORMAT}|{nonce}' squeue -h 2>/dev/null; _compute_queue_all=$?; "
        'test "$_compute_queue_date" -eq 0 -a "$_compute_queue_me" -eq 0 -a "$_compute_queue_all" -eq 0'
    )


def node_command(partitions: str = "") -> str:
    """sinfo (capacity) + squeue (occupancy) for the per-node table. sinfo is limited to
    ``partitions`` on the server; squeue lists every running job, whose nodes the parser matches.

    ``:|`` is sinfo's per-field suffix, giving pipe-delimited output. A fixed width (e.g.
    ``NodeHost:20``) truncates a long FQDN node name and runs it into the state column, which makes
    fully allocated nodes parse as idle, so no field has a width.
    """
    part = f"-p {partitions} " if partitions else ""
    return (
        f"sinfo -h -N {part}-O 'NodeHost:|,StateLong:|,CPUsState:|,Gres:|,GresUsed:|' "
        f"2>/dev/null | sort -u; _compute_nodes_info={FIRST_IN_PIPE}; echo @@JOBS; "
        f"squeue -h -t R -o '%N|%u' 2>/dev/null; _compute_nodes_jobs=$?; "
        'test "$_compute_nodes_info" -eq 0 -a "$_compute_nodes_jobs" -eq 0'
    )


#: Pending reasons, sorted by what ends the wait. Each entry is a regex matched against the start of a
#: reason name, so "AssocMaxJobs" covers "AssocMaxJobsLimit". The names are SLURM's documented ones
#: (https://slurm.schedmd.com/job_reason_codes.html); ``reason_class`` checks the three in this order.
#:
#: BLOCKING: the job cannot start until someone acts — it waits forever while looking
#: normal in squeue. A spent grant (``*Grp*Minutes``: usage of all jobs, past and present), a request
#: above a per-job or per-node cap or below a QOS minimum, an account/QOS/partition that will not
#: take the job, a hold, a dependency that can no longer be met.
#: "AssocMaxJobs" is documented as a per-user cap on RUNNING jobs, which would clear as jobs finish,
#: but it is also what an expired grant shows (with StartTime=Unknown) — so it stays here.
BLOCKING_REASONS = (
    "AssocMaxJobs",
    "AccountNotAllowed",
    r"(?:Assoc|QOS)Grp(?!\w*RunMinutes)\w*Minutes",
    r"(?:Assoc|QOS)Max\w*Per(?:Job|Node)",
    r"QOSMin\w",
    "AssociationTimeLimit",
    "QOSTimeLimit",
    "QOSNotAllowed",
    "InvalidAccount",
    "InvalidQOS",
    "PartitionDown",
    "PartitionInactive",
    "PartitionTimeLimit",
    "PartitionNodeLimit",
    "JobHeldAdmin",
    "JobHeldUser",
    "DependencyNeverSatisfied",
    "BadConstraints",
    "MaxMemPerLimit",
)
#: WAITING: a cap on what runs at the same time (group totals, ``*RunMinutes``, per-user counts).
#: It frees up as running jobs finish, so the job starts without anybody doing anything.
WAITING_REASONS = (
    r"(?:Assoc|QOS)Grp\w",
    r"QOSMax\w*PerUser",
    "AssocMaxSubmitJobLimit",
    "AssociationJobLimit",
    "AssociationResourceLimit",
    "QOSJobLimit",
    "QOSResourceLimit",
)
#: SELF_IMPOSED: the user's own throttle (the ``%N`` of a job array). Not a problem at all.
SELF_IMPOSED_REASONS = ("JobArrayTaskLimit",)

_REASON_CLASSES = tuple(
    (name, re.compile("|".join(f"(?:{pattern})" for pattern in patterns)))
    for name, patterns in (("blocking", BLOCKING_REASONS), ("waiting", WAITING_REASONS), ("self", SELF_IMPOSED_REASONS))
)


def reason_class(reason: str) -> str | None:
    """``"blocking"`` | ``"waiting"`` | ``"self"`` for a pending job's ``%R``, ``None`` for an
    ordinary one (Priority, Resources, ...). The most serious class any name in the field has wins."""
    names = re.findall(r"[A-Za-z_]+", reason or "")
    return next((cls for cls, pattern in _REASON_CLASSES if any(pattern.match(n) for n in names)), None)


# --------------------------------------------------------------------------- small pure helpers
def parse_duration(text: str) -> int | None:
    """SLURM elapsed/limit format -> seconds. ``MM:SS`` | ``HH:MM:SS`` | ``D-HH:MM:SS`` | ``D-HH``.

    ``None`` for the non-durations a time limit can print: ``UNLIMITED``, ``Partition_Limit`` (a
    pending job that takes the partition's default), ``INVALID``, ``N/A``.
    """
    text = (text or "").strip()
    if not text or text in ("N/A", "UNLIMITED", "INVALID", "Partition_Limit"):
        return None
    days = 0
    if "-" in text:
        head, _, text = text.partition("-")
        if not head.isdigit():
            return None
        days = int(head)
    parts = text.split(":")
    if not all(p.isdigit() for p in parts) or not parts:
        return None
    nums = [int(p) for p in parts]
    if len(nums) == 1:  # "2-04" -> 4 hours on the day form, 4 minutes otherwise
        h, m, s = (nums[0], 0, 0) if days else (0, nums[0], 0)
    elif len(nums) == 2:
        h, m, s = (nums[0], nums[1], 0) if days else (0, nums[0], nums[1])
    elif len(nums) == 3:
        h, m, s = nums
    else:
        return None
    return days * 86400 + h * 3600 + m * 60 + s


def eta_seconds(now: str, start: str) -> int | None:
    """Seconds until SLURM's estimated start.

    Both stamps are the cluster's own wall clock, so comparing them needs no timezone knowledge.
    Returns None for N/A / Unknown / unparseable — which is a real answer, not a failure: several
    sites never compute a start estimate.
    """
    if not start or not now or start.split("T")[0] in {"N/A", "Unknown", ""}:
        return None
    try:
        return int((datetime.fromisoformat(start) - datetime.fromisoformat(now)).total_seconds())
    except ValueError:
        return None


def queue_position(pending_priorities: dict[str, list[int]], part: str, prio: str) -> tuple[int | None, int | None]:
    """A job's rank among all pending jobs in its partition -> ``(rank, depth)``.

    SLURM exposes no queue position, so derive it: with backfill, priority order is the best
    available proxy for who runs next. ``(3, 57)`` reads as "two jobs ahead of this one".

    ``(None, depth)`` is the uniform-priority case and is distinct from ``(None, None)``: a site may
    not run multifactor priority at all — some give every pending job priority 1, so a rank would
    read "1/28" for all 28 of them, which is worse than saying nothing. Then only the queue depth is
    reported, because the order is decided by backfill.
    """
    if not prio.isdigit():
        return None, None
    peers = pending_priorities.get(part) or []
    if not peers:
        return None, None
    if len(set(peers)) == 1:
        return None, len(peers)
    p = int(prio)
    return sum(1 for q in peers if q > p) + 1, len(peers)


def _job_severity(state: str, blocked: bool) -> Severity:
    if blocked:
        return Severity.CRIT
    if state == "RUNNING":
        return Severity.OK
    if state == "PENDING":
        return Severity.INFO
    return Severity.UNKNOWN


def gres_gpus(gres: str) -> int | None:
    """GPUs per node in squeue's ``%b`` (tres-per-node): ``gres/gpu:1``, ``gres/gpu:a100:4``,
    ``gpu:2``; several GPU entries are summed. ``None`` when the field names no GPU count (``N/A``,
    another GRES) — that is "not stated", not zero: a job asking with ``--gpus`` prints ``N/A`` here."""
    counts = [int(n) for _, n in _GPU_GRES.findall(gres or "")]
    return sum(counts) if counts else None


# --------------------------------------------------------------------------- queue
@dataclass(slots=True)
class QueueParse:
    """Everything one ``queue_command`` round-trip yields: the user's jobs, ranked against the whole queue."""

    now: str = ""
    #: the remote user name the reply carried; the user's jobs are the rows with this ``%u``
    user: str = ""
    jobs: list[SlurmJob] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)


def _queue_row(text: str) -> dict[str, str]:
    """One squeue row without its terminator, split on the first 13 pipes (the name may hold more)."""
    p = text.split("|", len(_QUEUE_FIELDS) - 1)
    return dict(zip(_QUEUE_FIELDS, (*(x.strip() for x in p[:-1]), p[-1]), strict=True))


def parse_queue(out: str, nonce: str) -> QueueParse:
    """Parse ``queue_command(nonce)`` output into typed jobs plus the queue context needed for rank and ETA.

    The reply lists every job on the cluster once. Rank and slot bounds are computed over all of
    them; only the rows of the replying user become ``SlurmJob``s.

    A row is the lines up to the next one that ends in ``|<nonce>``, joined with a space where a
    newline was (a job name can hold one). Whatever such a name contains, including a complete
    pipe-separated line, stays inside that job's name. A line that cannot start a row (fewer than 13
    pipes) before the first row, or after a terminated one, is dropped, and so is an unterminated
    tail: the reply was cut short there.
    """
    now, me, section = "", "", "now"
    rows: list[dict[str, str]] = []
    terminator = f"|{nonce}"
    pending: list[str] = []  # the lines of the row being read

    for line in out.splitlines():
        line = line.strip()
        if section == "all" and pending:
            pending.append(line)  # inside a row everything is text, a marker line included
            if line.endswith(terminator):
                rows.append(_queue_row(" ".join(pending).removesuffix(terminator)))
                pending = []
            continue
        if line == "@@ME":
            section = "me"
            continue
        if line == "@@ALL":
            section = "all"
            continue
        if section == "now":
            # The first timestamp is the clock; a line before it is the login shell's (a banner
            # printed by a start-up file on the one-call-per-section path).
            if not now and _CLOCK.fullmatch(line):
                now = line
        elif section == "me":
            if line and not me:
                me = line
        elif section == "all" and line.count("|") >= len(_QUEUE_FIELDS) - 1:
            # A row starts here. The name is the last field and may itself contain "|": split on the
            # first 13 only. The row is complete once a line ends in the terminator, maybe this one.
            if line.endswith(terminator):
                rows.append(_queue_row(line.removesuffix(terminator)))
            else:
                pending = [line]

    # Per partition, over every user's jobs: the priorities of the pending ones and the end times of the running ones.
    pend: dict[str, list[int]] = {}
    ends: dict[str, list[str]] = {}
    for j in rows:
        if j["state"] == "PENDING" and j["prio"].isdigit():
            pend.setdefault(j["part"], []).append(int(j["prio"]))
        elif j["state"] == "RUNNING" and "T" in j["end"]:
            ends.setdefault(j["part"], []).append(j["end"])
    # The user's own rows, in any state squeue lists by default.
    # IDs: "123", array forms "123_4" / "123_[5-9%5]", and heterogeneous components "123+0".
    raw = [j for j in rows if me and j["user"] == me and re.fullmatch(r"\d+(?:[_+].*)?", j["id"])]

    first_free = {k: min(v) for k, v in ends.items() if v}
    res = QueueParse(now=now, user=me)

    for j in raw:
        state = j["state"]
        res.counts[state] = res.counts.get(state, 0) + 1
        job = SlurmJob(
            job_id=j["id"],
            name=j["name"],
            user=j["user"],
            account=j["account"] or None,
            partition=j["part"],
            state=state,
            nodes=int(j["nodes"]) if j["nodes"].isdigit() else 1,
            elapsed_s=parse_duration(j["time"]),
            time_limit_s=parse_duration(j["limit"]),
            reason=j["reason"],
            severity=Severity.UNKNOWN,
        )
        # %R is the NODELIST while running and the REASON while pending — one squeue field, two
        # meanings. Keep the raw value in `reason` (that is what the site said) and additionally
        # expose it as `nodelist` when it is one, so a renderer never has to re-guess.
        if state == "RUNNING":
            job.nodelist = j["reason"]
        # %b is the request per node; the job's total is that times its node count.
        per_node = gres_gpus(j["gres"])
        job.gpus = per_node * job.nodes if per_node is not None else None

        if state == "PENDING":
            job.blocked = reason_class(j["reason"]) == "blocking"
            secs = eta_seconds(now, j["start"])
            if secs is None:
                floor = eta_seconds(now, first_free.get(j["part"], ""))
                if floor is not None and floor > 0:
                    job.eta_kind, job.eta_s = EtaKind.SLOT, floor
                else:
                    # StartTime=Unknown with nothing running to wait for is how a dead allocation
                    # presents (AssocMaxJobsLimit); don't dress that up as "soon".
                    job.eta_kind, job.eta_s = EtaKind.NONE, None
            else:
                job.eta_kind, job.eta_s = EtaKind.ESTIMATE, secs
                try:
                    job.start_time = datetime.fromisoformat(j["start"])
                except ValueError:
                    job.start_time = None
            job.queue_rank, job.queue_depth = queue_position(pend, j["part"], j["prio"])

        job.severity = _job_severity(state, job.blocked)
        res.jobs.append(job)
    return res


# --------------------------------------------------------------------------- nodes
@dataclass(slots=True)
class NodeParse:
    """Per-node rows plus the three counters the capacity cell needs (free GPUs, GPUs, idle nodes),
    from one probe. Returning rows and counters from one parse means the nodes are never probed twice
    for one view.
    """

    rows: list[NodeRow] = field(default_factory=list)
    gpus_free: int = 0
    gpus_total: int = 0
    nodes_idle: int = 0


#: StateLong values of a node that can take a job now or once its jobs end. Everything else (down,
#: drained, draining, maint, reserved, fail, future, unknown, ...) cannot, however idle its GPUs look.
_USABLE_STATES = frozenset({"idle", "mixed", "allocated", "completing"})
#: sinfo's one-character state flags that also rule a node out: ``*`` not responding, ``~`` powered
#: off, ``#`` powering up, ``$`` in a maintenance reservation, ``@`` waiting for a reboot. ``-``
#: (planned for a job by the backfill scheduler) is not one of them.
_UNUSABLE_FLAGS = "*~#$@"


def node_is_usable(state: str) -> bool:
    """Whether a node in this sinfo state takes jobs, so that its unused GPUs count as free and it may count as idle."""
    words = [w for w in re.split(r"[^a-z_]+", state.lower()) if w]
    return bool(words) and all(w in _USABLE_STATES for w in words) and not any(flag in state for flag in _UNUSABLE_FLAGS)


def _node_severity(gpus_total: int, gpus_used: int, usable: bool = True) -> Severity:
    if gpus_total and not usable:
        return Severity.WARN  # the GPUs exist but the node takes no jobs
    if gpus_total and gpus_used == 0:
        return Severity.OK  # a whole free node is the thing you are looking for
    if gpus_total and gpus_used >= gpus_total:
        return Severity.WARN  # full: nothing to grab here
    return Severity.INFO


#: ``gpu:<count>`` or ``gpu:<type>:<count>``. A type name is anything up to the next ``:`` that is not
#: a separator of the field (``,``), a socket or index suffix (``(``) or space: sites name types
#: after the card (``nvidia_a100-sxm4-80gb``) or a MIG slice (``1g.10gb``).
_GPU_GRES = re.compile(r"(?<![A-Za-z0-9_])gpu:(?:([^:,()\s]+):)?(\d+)")

_HOSTLIST_BRACKET = re.compile(r"\[([^\[\]]*)\]")
#: More names than this from one entry is not a node list; the entry is then kept as written.
_HOSTLIST_MAX = 100_000


def _bracket_numbers(group: str) -> list[str] | None:
    """The numbers inside one ``[...]`` of a node list (``01-03,07`` -> ``01 02 03 07``, padded as
    the first one of a range is written), or ``None`` when it is not numbers and ranges."""
    out: list[str] = []
    for part in group.split(","):
        low, dash, high = part.partition("-")
        high = high if dash else low
        # The length check keeps int() away from a digit string long enough to raise.
        if not (low.isdecimal() and high.isdecimal()) or max(len(low), len(high)) > 12:
            return None
        if not 0 <= int(high) - int(low) < _HOSTLIST_MAX:
            return None
        if len(out) + int(high) - int(low) + 1 > _HOSTLIST_MAX:  # the total, not only each part, is capped
            return None
        out.extend(f"{number:0{len(low)}d}" for number in range(int(low), int(high) + 1))
    return out


def expand_hostlist(text: str) -> list[str]:
    """SLURM's compressed node list (squeue's ``%N``) as one name per node: ``n[01-03,07],gpu1`` ->
    ``n01 n02 n03 n07 gpu1``. An entry whose brackets cannot be read is kept as written — it then
    matches no node, which costs that job's nodes a user name and nothing else."""
    entries, depth, start = [], 0, 0
    for at, char in enumerate(text):  # the commas that separate entries are the ones outside brackets
        if char == "[":
            depth += 1
        elif char == "]":
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            entries.append(text[start:at])
            start = at + 1
    entries.append(text[start:])

    names: list[str] = []
    for entry in filter(None, (entry.strip() for entry in entries)):
        head, *rest = _HOSTLIST_BRACKET.split(entry)  # text, bracket, text, bracket, ..., text
        expanded: list[str] | None = [head]
        for group, tail in zip(rest[0::2], rest[1::2], strict=True):
            numbers = _bracket_numbers(group)
            if numbers is None or len(expanded) * len(numbers) > _HOSTLIST_MAX:
                expanded = None
                break
            expanded = [f"{name}{number}{tail}" for name in expanded for number in numbers]
        names.extend(expanded if expanded is not None else [entry])
    return names


def parse_nodes(out: str) -> NodeParse:
    """Parse ``node_command()`` output: sinfo capacity rows, then squeue occupancy."""
    users: dict[str, set[str]] = {}
    rows: list[NodeRow] = []
    section = "n"
    for line in out.splitlines():
        if line.strip() == "@@JOBS":
            section = "j"
            continue
        if section == "j":
            p = line.split("|")
            if len(p) == 2:
                # %N names every node of the job in one compressed list ("n[01-02]"). Shorten here
                # too: sinfo and squeue don't always agree on FQDN vs short host, and a mismatch
                # would silently drop the "who is on this node" column rather than error.
                for name in expand_hostlist(p[0]):
                    users.setdefault(name.split(".")[0], set()).add(p[1].strip())
            continue
        f = [x.strip() for x in line.split("|")]
        if len(f) < 4 or not f[0]:
            continue
        node, state, cpus = f[0].split(".")[0], f[1], f[2]  # short name: FQDNs add nothing here
        # Gres "gpu:h200:8(S:0-1)" and GresUsed "gpu:h200:7(IDX:0-1,3-7)" -> total 8, used 7 (0 when
        # GresUsed says none). Each field is summed on its own, because a node with two GPU types
        # lists both in each ("gpu:a100:2,gpu:v100:4").
        # The GRES type is optional: sites that never typed their GPUs report a bare "gpu:8 gpu:2"
        # (Discoverer does), and dropping those rows would report a busy cluster as having no GPUs.
        # The leading boundary keeps a differently-named GRES out — Discoverer's "gpu_biz:1" is a
        # separate pool that --gres=gpu:N never draws from, so it must not inflate the total.
        total, used = (_GPU_GRES.findall(text) for text in (f[3], f[4] if len(f) > 4 else ""))
        gtype = "+".join(dict.fromkeys(t for t, _ in total if t))
        gtot = sum(int(n) for _, n in total)
        gused = sum(int(n) for _, n in used)
        ca, _ci, _co, ct = (cpus.split("/") + ["0"] * 4)[:4]
        rows.append(
            NodeRow(
                node=node,
                state=state,
                gpu_type=gtype,
                gpus_total=gtot,
                gpus_used=gused,
                cpus_used=int(ca) if ca.isdigit() else 0,
                cpus_total=int(ct) if ct.isdigit() else 0,
                severity=_node_severity(gtot, gused, node_is_usable(state)),
            )
        )

    res = NodeParse(rows=rows)
    for r in rows:  # squeue is parsed after the node rows, so fill occupancy in a second pass
        r.users = sorted(users.get(r.node, []))
        usable = node_is_usable(r.state)  # GPUs on a down or drained node are capacity, not free capacity
        res.gpus_free += max(0, r.gpus_total - r.gpus_used) if usable else 0
        res.gpus_total += r.gpus_total
        # Idle: none of its GPUs in use, or on a node without GPUs none of its CPUs (when sinfo gave a count).
        unused = r.gpus_used == 0 if r.gpus_total else r.cpus_total > 0 and r.cpus_used == 0
        res.nodes_idle += 1 if usable and unused else 0
    return res
