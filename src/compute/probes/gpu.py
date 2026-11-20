"""GPU workstation probes: what the cards hold, and whose processes hold it.

A workstation has no scheduler, so "your jobs" means "your GPU-holding processes" and "free
capacity" means "memory no one has claimed". Two probes:

* ``GPU_PROBE`` — per-card memory and utilization.
* ``MYPROCS``  — every user's compute process joined to ``ps`` for owner, age and command line.

The card view answers "is there room", the process view answers "whom to ask if there isn't",
which is the question on a shared workstation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..model import GpuCard, GpuProc, Severity
from . import FIRST_IN_PIPE

# --------------------------------------------------------------------------- command strings
# nvidia-smi probe for GPU workstations: per-GPU memory and utilization. Its exit status is
# nvidia-smi's.
GPU_PROBE = (
    "echo @@GPUS; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu "
    "--format=csv,noheader,nounits 2>/dev/null"
)

# A workstation has no queue, so the user's jobs are the user's own GPU-holding processes, the
# workstation's equivalent of `squeue --me`. nvidia-smi's compute-apps are joined to ps for owner,
# age and command line.
MYPROCS = (
    # GPU inventory first (uuid -> index + total MiB) so a process's memory can be shown against the
    # capacity of the card it is actually on — "3.8/80G" is readable, a bare "3888MiB" is not.
    "echo @@GPUS; nvidia-smi --query-gpu=uuid,index,memory.total --format=csv,noheader,nounits 2>/dev/null; "
    "_compute_procs_gpu=$?; echo @@ME; whoami; _compute_procs_me=$?; echo @@PROCS; "
    "nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid --format=csv,noheader,nounits 2>/dev/null | "
    "while IFS=, read -r p m g; do p=${p// /}; m=${m// /}; g=${g// /}; "
    'u=$(ps -o user= -p $p 2>/dev/null | tr -d " "); u=${u:-?}; '
    # Every user's process is printed, not only the user's own: on a shared workstation the question
    # "can I take a GPU?" is answered by who else is on it and how much they hold. Only the user's
    # own rows cost the extra ps calls that fetch elapsed time and the command line.
    '[ "$u" = "$(whoami)" ] || { printf "%s|%s|%s|%s|%s|%s\\n" "$u" "$p" "$m" "$g" "" ""; continue; }; '
    'e=$(ps -o etime= -p $p 2>/dev/null | tr -d " "); '
    # Collapse absolute paths to basenames before truncating: a venv prefix like
    # /path/to/<proj>/.venv/bin/python is identical on every row and would otherwise consume the
    # whole width, hiding the one thing that identifies the run (the script and its arguments).
    'c=$(ps -o args= -p $p 2>/dev/null | sed -E "s#(/[^ ]*/)([^/ ]+)#\\2#g" | cut -c1-70); '
    'printf "%s|%s|%s|%s|%s|%s\\n" "$u" "$p" "$m" "$g" "$e" "$c"; done; '
    f'_compute_procs_apps={FIRST_IN_PIPE}; test "$_compute_procs_gpu" -eq 0 -a "$_compute_procs_me" -eq 0 '
    '-a "$_compute_procs_apps" -eq 0'
)

#: A card counts as free below this much held memory: a few hundred MiB is a
#: desktop compositor or a leaked context, not somebody's training run, and demanding literally
#: zero would report a usable card as busy forever.
IDLE_FLOOR_MIB = 2000
IDLE_FRACTION = 0.05


def is_idle(used_mib: int, total_mib: int) -> bool:
    """The idle test: ``used < max(2000 MiB, 5% of the card)``."""
    return used_mib < max(IDLE_FLOOR_MIB, int(total_mib * IDLE_FRACTION))


def parse_etime(text: str) -> int | None:
    """``ps -o etime`` -> seconds. Formats: ``MM:SS``, ``HH:MM:SS``, ``D-HH:MM:SS``."""
    text = (text or "").strip()
    if not text:
        return None
    days = 0
    if "-" in text:
        head, _, text = text.partition("-")
        if not head.isdigit():
            return None
        days = int(head)
    parts = text.split(":")
    if not parts or not all(p.isdigit() for p in parts) or len(parts) > 3:
        return None
    nums = [int(p) for p in parts]
    while len(nums) < 3:
        nums.insert(0, 0)
    return days * 86400 + nums[0] * 3600 + nums[1] * 60 + nums[2]


# --------------------------------------------------------------------------- GPU_PROBE
@dataclass(slots=True)
class CardParse:
    """The cards a probe listed. ``ok`` is False when the host has no nvidia-smi at all (a CPU-only
    machine), which is a different thing from "all cards free"."""

    cards: list[GpuCard] = field(default_factory=list)
    ok: bool = False


def parse_cards(out: str) -> CardParse:
    """Parse ``GPU_PROBE`` output into ``GpuCard`` rows."""
    res = CardParse()
    section = None
    for line in out.splitlines():
        line = line.strip()
        if line == "@@GPUS":
            section = "g"
            continue
        if section == "g":
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 4 and parts[0].isdigit():
                # nvidia-smi prints "[N/A]" for a field a card does not report: that card's number is
                # unknown, and the cards beside it are still read.
                used, total, util = (int(p) if p.isdigit() else None for p in parts[1:])
                if used is None or total is None:
                    severity = Severity.UNKNOWN
                else:
                    severity = Severity.OK if is_idle(used, total) else Severity.INFO
                res.cards.append(
                    GpuCard(index=int(parts[0]), mem_used_mib=used, mem_total_mib=total, util_pct=util, severity=severity)
                )
    res.ok = bool(res.cards)
    return res


# --------------------------------------------------------------------------- MYPROCS
@dataclass(slots=True)
class ProcParse:
    """Every compute process on the workstation, the user's own flagged, plus the card inventory
    that probe carried."""

    me: str = ""
    procs: list[GpuProc] = field(default_factory=list)
    #: uuid -> (card index, card total MiB), used to place a process on its card
    cards: dict[str, tuple[int, int]] = field(default_factory=dict)


def parse_procs(out: str) -> ProcParse:
    """Parse ``MYPROCS`` output. Other people's rows carry no age or command line (see the probe)."""
    res = ProcParse()
    section = None
    for line in out.splitlines():
        line = line.strip()
        if line in ("@@GPUS", "@@ME", "@@PROCS"):
            section = line
            continue
        if section == "@@GPUS":
            f = [x.strip() for x in line.split(",")]
            if len(f) == 3 and f[1].isdigit() and f[2].isdigit():
                res.cards[f[0]] = (int(f[1]), int(f[2]))
        elif section == "@@ME":
            res.me = res.me or line
        elif section == "@@PROCS":
            f = line.split("|", 5)  # the command line is the last field and may itself contain "|"
            if len(f) < 6 or not f[1].isdigit():
                continue
            user, pid, mib, uuid, elapsed, cmd = f[0], int(f[1]), f[2], f[3], f[4], f[5]
            index, _total = res.cards.get(uuid, (None, 0))
            mine = user == res.me
            res.procs.append(
                GpuProc(
                    pid=pid,
                    user=user,
                    mem_mib=int(mib) if mib.isdigit() else 0,
                    command=cmd if mine else "",
                    gpu_index=index,
                    elapsed_s=parse_etime(elapsed) if mine else None,
                    mine=mine,
                )
            )
    return res


def attach_procs(cards: list[GpuCard], procs: list[GpuProc]) -> None:
    """Hang each process off the card it runs on (matched by index). Unplaceable rows are dropped
    from the card view but stay in the flat list the caller holds."""
    by_index = {c.index: c for c in cards}
    for p in procs:
        card = by_index.get(p.gpu_index) if p.gpu_index is not None else None
        if card is not None:
            card.procs.append(p)
