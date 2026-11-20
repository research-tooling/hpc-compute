"""The terminal views.

Compact overview and detailed tables share the same freshness rules. Golden files guard the
layout, including explicit unknown values and retained observations after failed refreshes.

Two rules keep this module safe to extend:

* **It reads the snapshot and nothing else.** No ssh, no config files, no clock other than for
  staleness. Every number on screen came out of ``collect``.
* **It never decides how alarming something is.** ``Severity`` was computed once, in the
  collector; the tables below only map it to a color. A view that recomputed "is this bad?"
  could show the same condition yellow in one screen and red in another.
"""

from __future__ import annotations

import re
import shutil
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime

from .. import history
from ..model import (
    FAIL_AUTH,
    OUT_OF_SERVICE,
    Alert,
    Budget,
    BudgetKind,
    EtaKind,
    FleetSnapshot,
    Freshness,
    GpuProc,
    Kind,
    NodeRow,
    SectionStatus,
    ServerSnapshot,
    Severity,
    SlurmJob,
    freshness,
)
from .ui import (
    Cell,
    bar,
    bytes_h,
    c,
    display_width,
    ellipsize,
    finite,
    fit_lines,
    gauge,
    gib,
    human_h,
    mem_of,
    share_of,
    styled,
    table,
    wrap,
)

#: Jobs shown per server before the "… and N more" line.
JOB_LIMIT = 10
#: A card busier than this is not tagged FREE, however little memory is in use on it.
FREE_MAX_UTIL_PCT = 10
#: Data younger than this reads ``now``. It is the probe gate's floor on a cluster: no command can
#: fetch anything newer, and a live pass stamps its rows at the claim, seconds before they print.
NOW_S = 30
#: How much of a free text (an ssh error, a site tool's raw line) a cell shows: in the overview, beside
#: eight other columns, and in a table or a line where it is the widest thing.
TEXT_SHORT = 28
TEXT_LONG = 60


def terminal_width(width: int | None = None) -> int:
    """Use the live terminal width, with stable redirected output for files and tests."""
    if width is not None:
        return width
    return shutil.get_terminal_size(fallback=(120, 24)).columns if sys.stdout.isatty() else 120


def _section_status(s: ServerSnapshot, section: str):
    """Read optional section metadata without making legacy snapshots look fresh."""
    return (s.section_status or {}).get(section)


def _server_sections(s: ServerSnapshot) -> list[str]:
    sections = ["jobs"]
    if s.kind is Kind.BOX:
        sections.append("gpus")
    elif s.node_partitions is not None:
        sections.append("nodes")
    if any(b.kind is not BudgetKind.NONE for b in s.budgets) or (
        (status := _section_status(s, "budget")) is not None and status.error
    ):
        sections.append("budget")
    return sections


#: Least to most serious, for folding the sections of one row into one AGE cell.
_FRESHNESS_RANK = (
    Freshness.NOT_CONFIGURED,
    Freshness.CURRENT,
    Freshness.STALE,
    Freshness.UNKNOWN,
    Freshness.OFFLINE,
    Freshness.NEVER,
    Freshness.FAILED,
)


def age_short(age_s: int | None) -> str:
    """``now`` / ``45s`` / ``12m`` / ``3h`` / ``2d`` — the leading unit of ``dur_short``, ``?`` for no age."""
    if age_s is None:
        return "?"
    if age_s < NOW_S:
        return "now"
    return re.match(r"\d+[dhms]", dur_short(age_s)).group()  # type: ignore[union-attr]


def data_age(s: ServerSnapshot, sections: list[str], now: datetime | None = None) -> tuple[Freshness, int | None]:
    """The most serious freshness state among ``sections`` and the age of the oldest data in them."""
    clock = now or datetime.now()
    states = [freshness(s, name, clock) for name in sections]
    ages = [age for _, age in states if age is not None]
    worst = max((state for state, _ in states), key=_FRESHNESS_RANK.index, default=Freshness.NOT_CONFIGURED)
    return worst, max(ages, default=None)


def _row_ages(snapshot: FleetSnapshot, now: datetime | None) -> list[int]:
    """The age of each row's oldest data, in seconds, for the rows that have one: what AGE shows."""
    return [
        age for s in snapshot.servers if not _disabled(s) and (age := data_age(s, _server_sections(s), now)[1]) is not None
    ]


def fleet_age(snapshot: FleetSnapshot, now: datetime | None = None) -> str:
    """How old the data of a snapshot is, from the rows' own ages: ``45s old``, ``between 45s and 13m
    old`` when the rows differ, ``up to 13m old`` when some are current, ``current`` when all are,
    ``not read yet`` when no row has an age."""
    ages = _row_ages(snapshot, now)
    if not ages:
        return "not read yet"
    newest, oldest = age_short(min(ages)), age_short(max(ages))
    if oldest == "now":
        return "current"
    if newest == "now":
        return f"up to {oldest} old"
    return f"{newest} old" if newest == oldest else f"between {newest} and {oldest} old"


def age_cell(s: ServerSnapshot, sections: list[str], now: datetime | None = None) -> Cell:
    """The AGE column: how old the oldest data in this row is; ``!`` when the latest refresh of a
    section failed and the row shows what was read before it. Red for that, dim for current data."""
    state, age = data_age(s, sections, now)
    if _disabled(s) or state is Freshness.NOT_CONFIGURED:
        return styled("-", "dim")
    if state is Freshness.FAILED or (state is Freshness.NEVER and s.reachable):
        return styled(f"{age_short(age)} !", "red")
    if state is Freshness.CURRENT or age is None:
        return styled(age_short(age), "dim")
    return styled(age_short(age))


def fresh_label(s: ServerSnapshot, section: str, now: datetime | None = None) -> str:
    """The text after ``· jobs:`` in a detail header: ``current``, else the age and what went wrong."""
    state, age = freshness(s, section, now or datetime.now())
    if state is Freshness.NOT_CONFIGURED:
        return "not configured"
    if state is Freshness.UNKNOWN:
        return "age unknown"
    error = _section_status(s, section).error
    if age is None:  # never read, whether or not the server answers now
        return f"failed: {error}" if error else "no successful probe"
    if state is Freshness.OFFLINE:
        return f"unreachable; last read {age_short(age)} ago"
    if state is Freshness.FAILED:
        return f"{age_short(age)} old; last refresh failed: {error}"
    return "current" if state is Freshness.CURRENT else f"{age_short(age)} old"


def has_data(s: ServerSnapshot, section: str, now: datetime | None = None) -> bool:
    """Whether ``section`` has values to show, of whatever age."""
    state, age = freshness(s, section, now or datetime.now())
    return not _disabled(s) and (state is Freshness.UNKNOWN or age is not None)


def shown(s: ServerSnapshot, section: str, value: Cell | str, *, now: datetime | None = None) -> Cell | str:
    """A cell of ``section``: the value as it is when there is one, ``n/a`` or ``?`` when there is none."""
    state, _age = freshness(s, section, now or datetime.now())
    if _disabled(s) or state is Freshness.NOT_CONFIGURED:
        return styled("n/a", "dim")
    return value if has_data(s, section, now) else styled("?", "dim")


def status_cell(s: ServerSnapshot) -> Cell:
    """STATUS says what is true of the server now; how old its data is has its own column."""
    if _disabled(s):
        return styled("config", "dim")
    if s.reachable:
        return styled("online", "green")
    if s.link is not None and s.link.failure_kind == FAIL_AUTH:
        return styled("login needed", "yellow")
    return styled("unreachable", "red")


def refresh_failures(s: ServerSnapshot, now: datetime | None = None) -> list[Alert]:
    """One line per section whose latest refresh failed on a server that answers, unless the row
    already carries the collector's ``probe_error`` for it. Derived when drawn: it depends on the clock."""
    if _disabled(s) or not s.reachable or any(a.code == "probe_error" for a in s.alerts):
        return []
    out = []
    for section in _server_sections(s):
        state, age = freshness(s, section, now or datetime.now())
        if state in (Freshness.FAILED, Freshness.NEVER):
            kept = f"showing data from {age_short(age)} ago" if age is not None else "nothing read yet"
            error = _section_status(s, section).error or "no answer"
            out.append(Alert("probe_error", Severity.WARN, f"{s.name}: {section} refresh failed, {kept} — {error}"))
    return out


def alert_mark(alert: Alert) -> tuple[str, str]:
    """``(marker, color)`` of an alert: ``✗`` red, ``⚠`` yellow, ``·`` dim. The marker differs per
    severity so the order reads without color; anything that is not CRIT or WARN is a note."""
    return _ALERT_MARK.get(alert.severity, _ALERT_MARK[Severity.INFO])


def sorted_alerts(snapshot: FleetSnapshot, now: datetime | None = None, extra: Iterable[Alert] = ()) -> list[Alert]:
    """Every alert of the fleet, CRIT, then WARN, then INFO, each in the order of the table's rows —
    the one list the terminal, watch and HTML views print. It includes the failed refreshes derived
    when drawn (``refresh_failures``); ``extra`` are a view's own lines, sorted in with the rest."""
    alerts = [a for s in snapshot.servers for a in [*s.alerts, *refresh_failures(s, now)]] + list(extra)
    rank = {severity: i for i, severity in enumerate(_ALERT_ORDER)}
    alerts.sort(key=lambda a: rank.get(a.severity, len(rank) - 1))  # stable: servers keep the table's order
    return alerts


def alert_lines(snapshot: FleetSnapshot, *, detail: bool, now: datetime | None = None, width: int = 120) -> list[str]:
    """The alert block: CRIT, then WARN, then INFO, each in the order of the table's rows.

    INFO lines are notes (a server marked out of service, a queue that gave no estimate): they are
    printed with ``-d`` and counted otherwise, so the default view only lists what needs acting on.
    """
    alerts = sorted_alerts(snapshot, now)
    notes = [a for a in alerts if a.severity not in (Severity.CRIT, Severity.WARN)]
    out = []
    for alert in alerts if detail else alerts[: len(alerts) - len(notes)]:
        mark, style = alert_mark(alert)
        lines = wrap(alert.message, max(20, width - 5), break_long_words=False) or ["attention needed"]
        body = () if style == "yellow" else (style,)  # a warning keeps its plain text; red and dim carry through
        out.append(c(f"  {mark}  ", style) + c(lines[0], *body))
        out.extend("     " + c(line, *body) for line in lines[1:])
    if notes and not detail:
        count = f"{len(notes)} note{'s' if len(notes) > 1 else ''} (-d)"
        out.append(c(f"  … and {count}" if out else f"  … {count}", "dim"))
    return out


def job_totals(servers: list[ServerSnapshot], now: datetime | None = None) -> tuple[list[ServerSnapshot], str, str]:
    """``(servers counted, "19 running · 5 pending", "oldest data 14m" or "")`` for a totals line.

    Every row whose counts are on screen is counted, so the total is the sum of the column above it;
    what the reader needs beside it is how old the oldest of those counts is.
    """
    counted = [s for s in servers if has_data(s, "jobs", now) and s.capacity.jobs_running is not None]
    run = sum(s.capacity.jobs_running or 0 for s in counted)
    pend = sum(s.capacity.jobs_pending or 0 for s in counted)
    states = [freshness(s, "jobs", now or datetime.now()) for s in counted]
    old = [age for state, age in states if state is not Freshness.CURRENT and age is not None]
    unknown = sum(1 for _, age in states if age is None)
    caveat = [f"oldest data {age_short(max(old))}"] if old else []
    if unknown:
        caveat.append(f"{unknown} of unknown age")
    return counted, f"{run} running · {pend} pending", " · ".join(caveat)


# --------------------------------------------------------------------------- severity -> color
# One map per view, because the same enum means different things to the eye in different tables: a
# half-full node (INFO) is unremarkable and stays dim, while a pending job (also INFO) is the thing
# you are waiting on and is yellow.
_JOB_STYLE = {
    Severity.OK: ("green",),  # RUNNING
    Severity.INFO: ("yellow",),  # PENDING
    Severity.WARN: ("yellow",),
    Severity.CRIT: ("red",),  # blocked: this job can never start as submitted
}
#: SLURM states with no severity of their own but a color worth keeping.
_STATE_STYLE = {"COMPLETING": ("cyan",)}
_NODE_STYLE = {Severity.OK: ("green",), Severity.INFO: ("dim",), Severity.WARN: ("red",)}
_CAPACITY_STYLE = {Severity.OK: ("green",), Severity.WARN: ("red",)}
_FAIRSHARE_LABEL = {Severity.OK: "good", Severity.INFO: "reduced", Severity.WARN: "low priority"}
_FAIRSHARE_STYLE = {Severity.OK: ("green",), Severity.INFO: ("yellow",), Severity.WARN: ("red",)}
#: A metered grant or a disk, by the severity the collector gave it (``probes.budget``): the colors
#: of its alert and of its row in the HTML page.
_BUDGET_STYLE = {Severity.OK: ("green",), Severity.WARN: ("yellow",), Severity.CRIT: ("red",)}
#: The filled cells of a node's and a card's meter. A severity left out draws them in the terminal's
#: own color: dim filled cells beside the dim empty ones would not read as a bar.
_NODE_BAR_STYLE = {Severity.WARN: ("red",)}
_CARD_BAR_STYLE = {Severity.OK: ("green",)}
_GRANT_STYLE = {"active": "green", "expiring": "yellow", "expired": "red"}
#: Alerts print most serious first. The marker differs per severity so the order reads without color.
_ALERT_ORDER = (Severity.CRIT, Severity.WARN, Severity.INFO)
_ALERT_MARK = {Severity.CRIT: ("✗", "red"), Severity.WARN: ("⚠", "yellow"), Severity.INFO: ("·", "dim")}


# --------------------------------------------------------------------------- small formatters
def eta_short(seconds: int) -> str:
    """A wait, in hours and minutes and never days: ``38h34m``, ``55m``, ``1h17m``, ``42s``. Hours
    are unbounded on purpose: "38h34m" is easier to compare against a time limit than "1d14h"."""
    hours, rest = divmod(max(0, int(seconds)), 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m" if minutes else f"{secs}s"


def dur_short(seconds: int | None) -> str:
    """An elapsed time, with days: ``1d9h``, ``1h11m``, ``3m``, ``-`` for nothing yet."""
    if not seconds:
        return "-"
    d, rest = divmod(int(seconds), 86400)
    h, rest = divmod(rest, 3600)
    m, s = divmod(rest, 60)
    if d:
        return f"{d}d{h}h"
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m"
    return f"{s}s"


def cached_header(snapshot: FleetSnapshot, asked_s: float | None, now: datetime | None = None) -> str:
    """``cached · 4m old · 5 server(s)`` — the one line ``--cached`` adds above an otherwise identical
    view. The age is that of the data shown (``fleet_age``, from the rows' own ages).

    ``asked_s`` is how long ago a server was last asked. Where that is more recent than the newest
    data, a refresh has failed since, and ``last asked 1s ago`` follows the age."""
    ages = _row_ages(snapshot, now)
    line = f"cached · {fleet_age(snapshot, now)}"
    if asked_s is not None and ages and asked_s < min(ages) and age_short(int(asked_s)) != age_short(min(ages)):
        asked = age_short(int(asked_s))
        line += " · last asked " + ("just now" if asked == "now" else f"{asked} ago")
    return c(f"{line} · {len(snapshot.servers)} server(s)", "dim")


def _disabled(s: ServerSnapshot) -> bool:
    return s.status in OUT_OF_SERVICE


def _worst(severities: Iterable[Severity]) -> Severity:
    """The most alarming of ``severities``, ``UNKNOWN`` for none, ranked as the collector ranks them."""
    rank = (Severity.UNKNOWN, Severity.OK, Severity.INFO, Severity.WARN, Severity.CRIT)
    return max(severities, key=rank.index, default=Severity.UNKNOWN)


# --------------------------------------------------------------------------- derived views
@dataclass(slots=True)
class _BoxUsage:
    """What the GPU memory on a box is doing, split the way every box view needs it."""

    mine: list[GpuProc]
    others: list[GpuProc]
    mine_mib: int
    others_mib: int
    total_mib: int

    @property
    def free_mib(self) -> int:
        return max(0, self.total_mib - self.mine_mib - self.others_mib)

    @property
    def user_totals(self) -> list[tuple[str, int, int]]:
        """``(user, MiB, processes)`` for everyone else, biggest first."""
        return _per_user(self.others)

    @property
    def all_user_totals(self) -> list[tuple[str, int, int]]:
        """``(user, MiB, processes)`` for everyone on the box, the user included."""
        return _per_user(self.mine + self.others)


def _per_user(procs: list[GpuProc]) -> list[tuple[str, int, int]]:
    acc: dict[str, list[int]] = {}
    for p in procs:
        row = acc.setdefault(p.user, [0, 0])
        row[0] += p.mem_mib or 0
        row[1] += 1
    return sorted(((u, m, n) for u, (m, n) in acc.items()), key=lambda t: -t[1])


def _box_usage(s: ServerSnapshot) -> _BoxUsage:
    procs = [p for card in s.gpus for p in card.procs]
    mine = [p for p in procs if p.mine]
    others = [p for p in procs if not p.mine]
    # Capacity is per card: sum the distinct cards, not each process's card total (that counts a
    # shared card once per process and adds headroom that is not there).
    return _BoxUsage(
        mine=mine,
        others=others,
        mine_mib=sum(p.mem_mib or 0 for p in mine),
        others_mib=sum(p.mem_mib or 0 for p in others),
        total_mib=sum(card.mem_total_mib or 0 for card in s.gpus),
    )


def next_start(s: ServerSnapshot) -> tuple[int | None, bool]:
    """Soonest start across this server's pending jobs -> ``(seconds, is_only_a_slot)``.

    A real scheduler estimate always wins; the partition's next freeing slot is the fallback, and
    the flag stops a summary printing "~2h" (a prediction) when all that is known is "the next
    slot frees in 2h".
    """
    etas = [j.eta_s for j in s.jobs if j.eta_kind is EtaKind.ESTIMATE and j.eta_s is not None]
    if etas:
        return min(etas), False
    floors = [j.eta_s for j in s.jobs if j.eta_kind is EtaKind.SLOT and j.eta_s is not None]
    if floors:
        return min(floors), True
    return None, False


# --------------------------------------------------------------------------- budget cells
def default_grant_mark(b: Budget, s: ServerSnapshot) -> str:
    """`` ●`` on the default submit account (``current: true``) of a server with several grants, as in
    ``hpc doctor``; empty everywhere else (a box has no grant, a lone grant is trivially the default)."""
    return " ●" if s.kind is not Kind.BOX and b.current and len(s.budgets) > 1 else ""


def budget_grant(b: Budget, s: ServerSnapshot) -> str:
    """The GRANT column: the allocation's name, ``(workstation)`` where there is no grant at all, plus
    the default-account mark of ``default_grant_mark``."""
    if s.kind is Kind.BOX:
        return c("(workstation)", "dim")
    return (b.grant or "-") + default_grant_mark(b, s)


def budget_ends(b: Budget) -> Cell:
    """``2027-07-31 (128d)`` / ``... ENDED`` / the date alone where the days left are not known /
    ``-`` when the grant declares no end date."""
    if b.ends is None:
        return styled("-")
    left = b.days_left
    if left is not None and left >= 0:
        suffix = f"({left}d)"
    elif left is not None or b.grant_state == "expired":
        suffix = "ENDED"
    else:
        return styled(str(b.ends))
    return styled(f"{b.ends} ") + styled(suffix, _GRANT_STYLE.get(b.grant_state or "", "dim"))


def budget_runs_out(b: Budget, today: date, *, rate: bool = True, day: bool = True) -> Cell:
    """The RUNS OUT cell: ``2026-11-03 (22d) at 14 node-h/d`` — when a metered grant is empty at the
    rate of the last 7 days. Empty for a row with no rate; ``⚠`` and the warning color when that is
    before the grant ends (``history.runs_out_early``). ``rate=False`` leaves out the rate and
    ``day=False`` the date as well (``22d``), for a table that would not fit otherwise."""
    if b.burn_per_day is None:
        return styled("")
    rate_h = human_h(max(0.0, b.burn_per_day) if finite(b.burn_per_day) else b.burn_per_day)
    speed = f"at {rate_h} {b.unit or 'units'}/d"
    if b.runs_out is None:  # not being spent, or empty more than ten years from now
        return styled(f"- {speed}" if rate else "-")
    left = f"{max(0, (b.runs_out - today).days)}d"
    cell = f"{b.runs_out} ({left})" if day else left
    if rate:
        cell += f" {speed}"
    return styled(f"{cell} ⚠", "yellow") if history.runs_out_early(b) else styled(cell)


def amount_left(used: float, limit: float) -> str:
    """What a metered grant has left, never below 0: ``1.3k``; ``?`` where a number is not finite."""
    left = limit - used
    return human_h(max(0.0, left)) if finite(left) else "?"


def percent_left(used: float, limit: float) -> str | None:
    """The share of ``limit`` left, as ``80%``; ``None`` for a limit of 0 or less, or a number that is
    not finite, which have no share."""
    share = share_of(limit - used, limit)
    return f"{max(0.0, share) * 100:.0f}%" if share is not None else None


def factor_text(fairshare: float, digits: int = 3) -> str:
    """A fairshare factor as printed (``0.400``); ``?`` for one that is not a finite number."""
    return f"{fairshare:.{digits}f}" if finite(fairshare) else "?"


def budget_style(b: Budget) -> tuple[str, ...]:
    """The color of a metered grant's or a disk's meter: the one its severity has (``_BUDGET_STYLE``)."""
    return _BUDGET_STYLE.get(b.severity, ())


def _usage_meter(used: float, limit: float, unit: str | None, styles: tuple[str, ...]) -> str:
    """``██░░░░░░░░   20%  200/1.0k node-h``; the numbers alone for a limit of 0 or less, or a number
    that is not finite, which have no share."""
    numbers = f"{human_h(used)}/{human_h(limit)} {unit or ''}".rstrip()
    frac = share_of(used, limit)
    if frac is None:
        return numbers
    return f"{bar(frac, *styles)} {frac * 100:4.0f}%  {numbers}"


def budget_usage(b: Budget, s: ServerSnapshot) -> str:
    """The wide budget cell — a meter plus the numbers behind it (``hpc budget``)."""
    if _disabled(s):
        return c(s.status_note or s.status or "disabled", "dim")
    if b.kind is BudgetKind.QUOTA and b.used is not None and b.limit is not None:
        here = f" ({human_h(b.used)} here)" if b.pool_used is not None else ""  # the rest is the other sites'
        return _usage_meter(b.spent, b.limit, b.unit, budget_style(b)) + here
    if b.kind is BudgetKind.POOLED and b.used is not None:
        return f"{human_h(b.used)} {b.unit or ''} used".replace("  ", " ")
    if b.kind is BudgetKind.FAIRSHARE and b.fairshare is not None:
        f = b.fairshare
        label = _FAIRSHARE_LABEL.get(b.severity, "unknown")
        # The meter shows the share consumed (1 - factor): a full bar is a heavy user, as a full
        # quota bar is, so the two accounting systems read the same way.
        meter = f"{bar(1 - f, *_fairshare_style(b))} " if finite(f) else ""
        return meter + c(f"fairshare {factor_text(f)} ({label})", *_fairshare_style(b))
    if b.kind is BudgetKind.DISK and b.frac is not None:
        used = bytes_h(b.used or 0)
        size = bytes_h(b.limit or 0)
        free = bytes_h(b.free or 0)
        if not finite(b.frac):
            return f"disk  {used}/{size} ({free} free)"
        pct = f"{b.frac * 100:.0f}%"
        return f"{bar(b.frac, *budget_style(b))} {pct:>4} disk  {used}/{size} ({free} free)"
    if b.kind is BudgetKind.RAW and b.raw:
        return c(ellipsize(b.raw, TEXT_LONG), "dim")
    if b.kind is BudgetKind.ERROR:
        return c(ellipsize(f"error: {b.note or 'probe failed'}", TEXT_LONG), "red")
    return c("no probe configured", "dim")


def _fairshare_style(b: Budget) -> tuple[str, ...]:
    """The color of a fairshare factor, in every table and on its meter: the band its severity names."""
    return _FAIRSHARE_STYLE.get(b.severity, ("dim",))


def _summed(s: ServerSnapshot) -> list[Budget]:
    """The grants ``quota_sum`` adds up: a server's live QUOTA grants when 2+ of them share one unit."""
    live = [
        b
        for b in s.budgets
        if b.kind is BudgetKind.QUOTA and b.used is not None and b.limit is not None and b.grant_state != "expired"
    ]
    return live if len(live) >= 2 and len({b.unit for b in live}) == 1 else []


def quota_sum(s: ServerSnapshot) -> tuple[float, float, str | None] | None:
    """Σused/Σlimit over a server's live QUOTA grants, when 2+ of them share one unit.

    On a multi-grant cluster the total answers "how much compute is left on this cluster": it sums
    hours and derives the percentage again, never averaging the per-grant percentages (wrong as soon
    as the limits differ). Expired grants are excluded: their leftover
    is not spendable. ``None`` means "no meaningful total" (a single grant, mixed units, or
    nothing metered) and the caller falls back to the first budget alone.
    """
    summed = _summed(s)
    if not summed:
        return None
    return sum(b.spent for b in summed), sum(b.limit for b in summed), summed[0].unit


def total_style(s: ServerSnapshot) -> tuple[str, ...]:
    """The color of the total's meter: that of the most alarming grant in it."""
    return _BUDGET_STYLE.get(_worst(b.severity for b in _summed(s)), ())


def budget_cell(s: ServerSnapshot) -> Cell:
    """The overview's REMAINING cell. With several metered grants in one unit it leads with what is
    left across all of them, then the one grant the next job is billed to:
    ``250 node-h (default 80)``.

    The total (``quota_sum``, the same number as ``hpc budget``'s total row) is what the cluster still
    has. A total alone would hide a nearly empty pool behind a full one, and a job is billed to one
    account, so the parenthetical names that account's remaining hours: the grant marked ``current: true``
    while it is live (``default``), and where no live grant is marked, the one with the largest
    fraction spent (``worst``). A spent grant raises its own alert as well.

    One metered grant shows its remaining and percentage (``800 node-h (80%)``). Grants in different
    units have no total and show the default or worst grant alone (``9 node-h (1%; worst of 2)``),
    as fairshare accounts do with their factor (``fairshare 0.400 (default of 2)``). A grant with a
    limit of 0 or less has no percentage.
    """
    live, metered, shares = _live_budgets(s)
    if not live:
        return styled("expired; no active grant")
    if metered:
        chosen, which = _named_grant(metered)
        total = quota_sum(s)
        if total is not None:
            used, limit, unit = total
            left = f"{amount_left(used, limit)} {unit or ''}".rstrip()
            return styled(f"{left} ({which} {amount_left(chosen.spent, chosen.limit)})")
        return _budget_remaining(chosen, s, among=f"{which} of {len(metered)}" if len(metered) > 1 else "")
    if len(shares) > 1:
        chosen, which = _named_share(shares)
        return styled(f"fairshare {factor_text(chosen.fairshare)} ({which} of {len(shares)})", *_fairshare_style(chosen))
    return _budget_remaining(live[0], s)


def _live_budgets(s: ServerSnapshot) -> tuple[list[Budget], list[Budget], list[Budget]]:
    """A server's budgets that have not expired: all of them, the metered ones, the fairshare ones."""
    live = [b for b in s.budgets if b.grant_state != "expired"]
    metered = [b for b in live if b.kind is BudgetKind.QUOTA and b.used is not None and b.limit is not None]
    shares = [b for b in live if b.kind is BudgetKind.FAIRSHARE and b.fairshare is not None]
    return live, metered, shares


def _named_grant(metered: list[Budget]) -> tuple[Budget, str]:
    """The metered grant REMAINING names: the default submit account, else the one with the largest fraction spent."""
    default = next((b for b in metered if b.current), None)
    if default is not None:
        return default, "default"
    return max(metered, key=lambda b: (b.spent / b.limit) if b.limit > 0 else 1.0), "worst"


def _named_share(shares: list[Budget]) -> tuple[Budget, str]:
    """The fairshare account REMAINING names: the default submit account, else the lowest factor."""
    default = next((b for b in shares if b.current), None)
    if default is not None:
        return default, "default"
    return min(shares, key=lambda b: b.fairshare), "worst"


def budget_left(s: ServerSnapshot) -> tuple[float, tuple[str, ...]] | None:
    """The share REMAINING's bar shows, with its color — of the first quantity ``budget_cell`` prints.

    Several metered grants in one unit: what is left of their total. One metered grant, or grants in
    different units: what is left of the grant the cell names. Fairshare: the factor itself (1.0 is
    an untouched account). A box: the free share of its disk. ``None`` where the cell has no share
    to draw: a limit of 0 or less, a number that is not finite, a pooled allocation, no live grant,
    raw or failed probe output, a server out of service.

    A quota and a disk take the color of their severity (``budget_style``; the total, that of its
    most alarming grant), a fairshare account the color of its band.
    """
    if _disabled(s):
        return None
    live, metered, shares = _live_budgets(s)
    if not live:
        return None
    if metered:
        total = quota_sum(s)
        chosen, _which = _named_grant(metered)
        used, limit = total[:2] if total is not None else (chosen.spent, chosen.limit)
        share = share_of(used, limit)
        if share is None:
            return None
        return 1.0 - share, total_style(s) if total is not None else budget_style(chosen)
    first = _named_share(shares)[0] if len(shares) > 1 else live[0]
    if first.kind is BudgetKind.FAIRSHARE and finite(first.fairshare):
        return first.fairshare, _fairshare_style(first)
    if first.kind is BudgetKind.DISK and finite(first.frac):
        return 1.0 - first.frac, budget_style(first)
    return None


#: The parenthetical ``budget_cell`` adds on a multi-grant cluster — what the overview takes out of
#: REMAINING where the table is too wide.
_GRANT_COUNT = r"; (?:default|worst) of \d+| \((?:default|worst) [^()]+\)"


def ends_cell(s: ServerSnapshot) -> Cell:
    """The overview's ENDS cell: the nearest end date among the grants still live — the next deadline
    to act on. A grant that has ended is reported by its alert and does not hide that deadline, and
    a server marked out of service has none: its grant's date would read as compute still to be used."""
    dated = [b for b in s.budgets if b.ends is not None and b.grant_state != "expired"]
    if not dated or _disabled(s):
        return styled("-")
    return budget_ends(min(dated, key=lambda b: b.ends))


def _without_empty_ends(headers: list[str], rows: list[list[str]], align: str = "") -> tuple[list[str], list[list[str]], str]:
    """Drop the trailing ENDS column when no row has a date in it (most sites declare none)."""
    if headers[-1] != "ENDS" or any(row[-1] != "-" for row in rows):
        return headers, rows, align
    return headers[:-1], [row[:-1] for row in rows], align[: len(headers) - 1]


def _without_empty_runs_out(headers: list[str], rows: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    """Drop the RUNS OUT column when no row has a rate (no metered grant, or under a day of history)."""
    if "RUNS OUT" not in headers or any(row[headers.index("RUNS OUT")] for row in rows):
        return headers, rows
    at = headers.index("RUNS OUT")
    return headers[:at] + headers[at + 1 :], [row[:at] + row[at + 1 :] for row in rows]


def budget_short(b: Budget, s: ServerSnapshot) -> Cell:
    """The narrow budget cell that has to fit beside jobs and capacity (``hpc`` overview)."""
    if _disabled(s):
        return styled("disabled", "dim")
    if b.kind is BudgetKind.QUOTA and b.used is not None and b.limit is not None:
        return styled(f"{human_h(b.spent)}/{human_h(b.limit)} {b.unit or ''}".rstrip())
    if b.kind is BudgetKind.POOLED and b.used is not None:
        return styled(f"{human_h(b.used)} {b.unit or ''} used ({b.pool} pool)".replace("  ", " "))
    if b.kind is BudgetKind.FAIRSHARE and b.fairshare is not None:
        return styled(f"fairshare {factor_text(b.fairshare, 2)}", *_fairshare_style(b))
    if b.kind is BudgetKind.DISK and b.frac is not None:
        pct = f"{b.frac * 100:.0f}% " if finite(b.frac) else ""
        return styled(f"{pct}disk ({bytes_h(b.free or 0)} free)")
    if b.kind is BudgetKind.RAW and b.raw:
        return styled(ellipsize(b.raw, TEXT_SHORT), "dim")
    if b.kind is BudgetKind.ERROR:
        return styled(ellipsize(f"error: {b.note or 'probe failed'}", TEXT_SHORT), "red")
    return styled("no probe configured", "dim")


# --------------------------------------------------------------------------- capacity cell
def capacity_cell(s: ServerSnapshot, *, word: bool = True) -> Cell:
    """FREE CAPACITY: free GPUs where nodes are visible, idle nodes on a cluster that reports nodes and
    no GPUs, free GPU memory on a box, else ``-``.

    ``word=False`` leaves out the closing "free": behind a bar, under a column titled FREE CAPACITY,
    it says nothing the bar and the title have not said."""
    style = _CAPACITY_STYLE.get(s.capacity.severity, ("dim",))
    free_word = " free" if word else ""
    if s.kind is Kind.BOX:
        u = _box_usage(s)
        if u.total_mib:
            return styled(f"{gib(u.free_mib)} of {gib(u.total_mib)}{free_word}", *style)
    elif s.capacity.gpus_total:
        free = s.capacity.gpus_free if s.capacity.gpus_free is not None else "?"
        return styled(f"{free} of {s.capacity.gpus_total} GPUs{free_word}", *style)
    elif s.capacity.nodes_total:
        idle = s.capacity.nodes_idle if s.capacity.nodes_idle is not None else "?"
        return styled(f"{idle} of {s.capacity.nodes_total} nodes idle", *style)
    return styled("-", "dim")


def capacity_left(s: ServerSnapshot) -> tuple[float, tuple[str, ...]] | None:
    """The share FREE CAPACITY's bar shows, with the cell's own color: free GPUs of all GPUs on a
    cluster, idle nodes of all nodes on a cluster with no GPUs, free GPU memory of all GPU memory on
    a box. ``None`` where there is no count.

    Where the cell is dim (a row whose capacity has no severity) the filled cells are left in the
    terminal's own color: dim on the dim empty cells would not read as a bar."""
    style = _CAPACITY_STYLE.get(s.capacity.severity, ())
    if s.kind is Kind.BOX:
        u = _box_usage(s)
        return (u.free_mib / u.total_mib, style) if u.total_mib else None
    if s.capacity.gpus_total:
        return (s.capacity.gpus_free / s.capacity.gpus_total, style) if s.capacity.gpus_free is not None else None
    if s.capacity.nodes_total and s.capacity.nodes_idle is not None:
        return s.capacity.nodes_idle / s.capacity.nodes_total, style
    return None


def _budget_remaining(b: Budget, s: ServerSnapshot, *, unit: bool = True, among: str = "") -> Cell:
    """What one budget has left. A metered grant's parenthetical holds its percentage and ``among``, which
    names it among several (``default of 2``)."""
    if b.kind is BudgetKind.QUOTA and b.used is not None and b.limit is not None:
        parenthetical = "; ".join(filter(None, [percent_left(b.spent, b.limit), among]))
        parts = [amount_left(b.spent, b.limit), b.unit if unit else None, f"({parenthetical})" if parenthetical else None]
        return styled(" ".join(filter(None, parts)))
    if b.kind is BudgetKind.POOLED:
        return styled(f"{b.pool} pool", "dim")
    if b.kind is BudgetKind.FAIRSHARE and b.fairshare is not None:
        return styled(f"fairshare {factor_text(b.fairshare)}; no quota", *_fairshare_style(b))
    if b.kind is BudgetKind.DISK and b.frac is not None:
        return styled(f"disk {bytes_h(b.free or 0)} free")
    return budget_short(b, s)


def next_cell(s: ServerSnapshot) -> Cell:
    nxt, bound = next_start(s)
    if nxt is None:
        return styled("-", "dim")
    if nxt <= 0:
        return styled("now", "green")
    return styled(("slot~" if bound else "~") + eta_short(nxt), "yellow")


def note_cell(s: ServerSnapshot) -> str:
    """The NOTE column of ``hpc jobs``: why a server has nothing, or what is on the box."""
    if _disabled(s):
        return c(s.status_note or s.status or "disabled", "dim")
    if not s.reachable and s.error:
        return c(ellipsize(f"error: {s.error}", TEXT_LONG), "red")
    if s.kind is Kind.BOX:
        u = _box_usage(s)
        bits = []
        if u.mine:
            bits.append(f"{gib(u.mine_mib)} yours")
        if u.others:
            bits.append(f"{gib(u.others_mib)} others")
        return " · ".join(bits)
    return ""


# --------------------------------------------------------------------------- job blocks
# The headers and the ``*_rows`` builders below are public because the HTML renderer builds the same
# tables from them. Sharing the row builders (rather than reimplementing the columns there) is what
# keeps the two views showing the same cells: with color off every cell is already plain text.
SLURM_HEADERS = ["JOBID", "STATE", "TIME", "NODES", "STARTS", "QUEUE", "NAME / REASON"]
BOX_HEADERS = ["PID", "STATE", "TIME", "GPU", "MEM", "COMMAND"]


def job_state(job: SlurmJob) -> Cell:
    """The STATE cell, in the color of the job's severity (a blocked job is red), or of its state
    where that has a color of its own (``_STATE_STYLE``)."""
    return styled(job.state, *(_STATE_STYLE.get(job.state) or _JOB_STYLE.get(job.severity, ())))


def job_starts(job: SlurmJob) -> Cell:
    """The STARTS cell: the scheduler's estimate, the partition's next free slot, ``?`` for a pending
    job with neither, ``-`` for a job that is not pending."""
    if job.state != "PENDING":
        return styled("-")
    if job.eta_kind is EtaKind.ESTIMATE and job.eta_s is not None:
        secs = job.eta_s
        style = "green" if secs <= 3600 else "yellow" if secs <= 86400 else "red"
        return styled("now" if secs <= 0 else "~" + eta_short(secs), style)
    if job.eta_kind is EtaKind.SLOT and job.eta_s is not None:
        # Not ">=": the slot is a property of the partition, not a bound on this job's start.
        return styled("slot~" + eta_short(job.eta_s), "dim")
    return styled("?", "dim")


def job_queue(job: SlurmJob) -> Cell:
    """The QUEUE cell of a pending job: its rank among the jobs waiting, ``?/N`` where only the depth
    is known, ``-`` where neither is (or the job is not pending)."""
    if job.state != "PENDING" or not job.queue_depth:
        return styled("-")
    if job.queue_rank is not None:
        return styled(f"{job.queue_rank}/{job.queue_depth}")
    return styled(f"?/{job.queue_depth}", "dim")  # uniform priorities: the depth is known, a rank would mean nothing


def job_time(job: SlurmJob) -> str:
    """The TIME cell: how long the job has run and, for a running job with a limit, of how much
    (``8m/2h``) — the limit is when SLURM ends the job whether or not it has finished."""
    elapsed = dur_short(job.elapsed_s)
    if job.state == "RUNNING" and job.time_limit_s is not None and job.elapsed_s is not None:
        return f"{elapsed}/{dur_short(job.time_limit_s)}"
    return elapsed


def slurm_job_rows(s: ServerSnapshot) -> list[list[str]]:
    return [
        [
            j.job_id,
            str(job_state(j)),
            job_time(j),
            str(j.nodes),
            str(job_starts(j)),
            str(job_queue(j)),
            f"{j.name}  {j.reason}".strip(),
        ]
        for j in s.jobs
    ]


def box_job_rows(s: ServerSnapshot) -> list[list[str]]:
    totals = {card.index: card.mem_total_mib or 0 for card in s.gpus}
    u = _box_usage(s)
    return [
        [
            str(p.pid),
            c("RUNNING", "green"),
            dur_short(p.elapsed_s),
            f"gpu{p.gpu_index}",
            mem_of(p.mem_mib or 0, totals.get(p.gpu_index, 0) if p.gpu_index is not None else 0),
            p.command,
        ]
        for p in u.mine
    ]


def box_summary(s: ServerSnapshot) -> str:
    u = _box_usage(s)
    bits = [f"{len(u.mine)} yours ({gib(u.mine_mib)})" if u.mine else "none of yours"]
    if u.others:
        bits.append(f"{len(u.others)} other proc(s) from {len(u.user_totals)} user(s) ({gib(u.others_mib)})")
    bits.append(c(f"{gib(u.free_mib)} free of {gib(u.total_mib)}", *_CAPACITY_STYLE.get(s.capacity.severity, ("dim",))))
    return " · ".join(bits)


def slurm_summary(s: ServerSnapshot) -> str:
    run = s.capacity.jobs_running or 0
    pend = s.capacity.jobs_pending or 0
    held = sum(j.nodes for j in s.jobs if j.state == "RUNNING")
    bits = [f"{run} running", f"{pend} pending"]
    if held:
        bits.append(f"{held} node(s) held")
    nxt, bound = next_start(s)
    if nxt is not None:
        bits.append("next now" if nxt <= 0 else ("next slot frees ~" if bound else "next ~") + eta_short(nxt))
    elif pend:
        bits.append("no start estimate")
    return " · ".join(bits)


def others_line(s: ServerSnapshot) -> str:
    totals = _box_usage(s).user_totals
    if not totals:
        return ""
    return "others: " + " · ".join(f"{u} {gib(m)} ({n}p)" for u, m, n in totals)


def job_block(
    s: ServerSnapshot,
    *,
    limit: int | None = JOB_LIMIT,
    now: datetime | None = None,
    width: int | None = None,
    show_all: str | None = None,
) -> str:
    """Per-server job detail — the same block for the overview's ``-d`` and for ``hpc jobs``.

    ``show_all`` is what the ``… and N more`` line names as the way to list every job: by default
    the command ``hpc jobs <server> --all``; ``hpc jobs`` itself passes only its flag, ``--all``."""
    box = s.kind is Kind.BOX
    rows = box_job_rows(s) if box else slurm_job_rows(s)
    others = others_line(s) if box else ""
    if not rows and not others:
        return ""

    section = "gpus" if box else "jobs"
    out = ["", c(s.name, "bold") + c(f" · {section}: {fresh_label(s, section, now)}", "dim")]
    shown = rows if limit is None else rows[:limit]
    if shown:
        out.append(table(BOX_HEADERS if box else SLURM_HEADERS, shown, indent="  ", width=width))
    if limit is not None and len(rows) > limit:
        out.append(c(f"  … and {len(rows) - limit} more ({show_all or f'hpc jobs {s.name} --all'})", "dim"))
    if others:
        out.append(c("  " + others, "dim"))
    summary = box_summary(s) if box else slurm_summary(s)
    if summary:
        out.append(c(f"  ── {summary}", "dim"))
    return "\n".join(out)


# --------------------------------------------------------------------------- node block
#: Column 2 (the meter) and column 5 (the free count) have no label in the terminal: in a
#: fixed-width table a bar and "1 free" need no heading. The HTML view labels them, because a
#: browser table with two blank headers looks broken.
NODE_HEADERS = ["NODE", "STATE", "", "GPUS", "CPUS", "", "USERS"]


def node_free(n: NodeRow) -> str:
    """What a node has to offer: ``ALL FREE``, ``3 free``, ``full``, or its state where it takes no
    jobs. Shared with ``hpc watch``, so the two node tables word it the same way."""
    if n.severity is Severity.OK:
        return c("ALL FREE", "green", "bold")
    if n.severity is Severity.WARN:
        # WARN with GPUs to spare is the collector's mark for a node that takes no jobs (down, drained).
        return c("full" if n.gpus_used >= n.gpus_total else n.state, "red")
    return f"{n.gpus_total - n.gpus_used} free"


def node_rows(s: ServerSnapshot) -> list[list[str]]:
    rows = []
    for n in s.nodes:
        frac = (n.gpus_used / n.gpus_total) if n.gpus_total else 0.0
        rows.append(
            [
                n.node,
                c(n.state, *_NODE_STYLE.get(n.severity, ("dim",))),
                str(bar(frac, *_NODE_BAR_STYLE.get(n.severity, ()))),
                f"{n.gpus_used}/{n.gpus_total} {n.gpu_type}" if n.gpus_total else "-",
                f"{n.cpus_used}/{n.cpus_total}",
                node_free(n),
                ", ".join(n.users[:4]) or c("-", "dim"),
            ]
        )
    return rows


def node_block(s: ServerSnapshot, now: datetime | None = None, *, width: int | None = None) -> str:
    """Per-node occupancy for one cluster: is the hardware idle, and did a GPU disappear?"""
    if not s.nodes:
        return ""
    parts = ",".join(s.node_partitions or []) or "all partitions"
    free = s.capacity.gpus_free or 0
    total = s.capacity.gpus_total or 0
    return "\n".join(
        [
            "",
            f"{c('● ' + s.name, 'bold')}  ({parts}) · nodes: {fresh_label(s, 'nodes', now)}",
            table(NODE_HEADERS, node_rows(s), indent="  ", align="<<<>><<", width=width),
            c(f"  ── {free} of {total} GPUs free across {len(s.nodes)} node(s)", "dim"),
        ]
    )


# --------------------------------------------------------------------------- the views
#: The fleet table. The terminal, ``hpc watch`` and the HTML page all build their rows with
#: ``overview_row``, so a cell cannot say one thing in one view and another in the next.
OVERVIEW_HEADERS = ["SERVER", "STATUS", "AGE", "RUN", "PEND", "NEXT", "FREE CAPACITY", "REMAINING", "ENDS"]


#: Cells of the bar that leads FREE CAPACITY and REMAINING, and of the narrower one tried before the
#: bars are given up for width.
BAR_WIDTH = 8
BAR_NARROW = 5


def _led_by_gauge(left: tuple[float, tuple[str, ...]] | None, text: Cell, width: int) -> Cell:
    if left is None or not width:
        return text
    share, styles = left
    return gauge(share, *styles, width=width) + " " + text


def overview_cells(
    s: ServerSnapshot, now: datetime | None = None, *, compact: bool = False, bars: int = 0, parentheses: bool = True
) -> list[Cell]:
    """One server's cells under ``OVERVIEW_HEADERS``, with their colors. ``compact`` writes the
    capacity and the budget in fewer characters (an 80-column terminal), with the same numbers;
    ``parentheses=False`` leaves out the grant ``budget_cell`` names beside a multi-grant total.

    ``bars`` is the width of the bar that leads FREE CAPACITY and REMAINING, 0 for none. A bar shows
    the share that is left (``capacity_left``, ``budget_left``) — full means everything is free —
    and adds nothing the text does not say, so it is the first thing to go where the table is too wide."""
    run = s.capacity.jobs_running
    pend = s.capacity.jobs_pending
    free_share = capacity_left(s) if bars else None
    capacity = _led_by_gauge(free_share, capacity_cell(s, word=free_share is None), bars)
    capacity = shown(s, "gpus" if s.kind is Kind.BOX else "nodes", capacity, now=now)
    budget = _led_by_gauge(budget_left(s) if bars else None, budget_cell(s), bars)
    budget = shown(s, "budget", budget, now=now)
    if compact:
        budget = budget.sub(rf"({_GRANT_COUNT}|; no quota)", "")
        capacity = capacity.sub(" of ", "/")
    elif not parentheses:
        budget = budget.sub(_GRANT_COUNT, "")
    return [
        styled(s.name),
        status_cell(s),
        age_cell(s, _server_sections(s), now),
        shown(s, "jobs", styled(str(run), "green") if run is not None else styled("?", "dim"), now=now),
        shown(s, "jobs", styled(str(pend), "yellow") if pend is not None else styled("?", "dim"), now=now),
        shown(s, "jobs", next_cell(s), now=now),
        capacity,
        budget,
        ends_cell(s),
    ]


def overview_row(
    s: ServerSnapshot, now: datetime | None = None, *, compact: bool = False, bars: int = 0, parentheses: bool = True
) -> list[str]:
    """``overview_cells`` as the terminal prints them; plain text while color is off."""
    return [str(cell) for cell in overview_cells(s, now, compact=compact, bars=bars, parentheses=parentheses)]


#: What the overview gives up, in this order, until the table fits: ``(grant parenthetical, bar width)``.
#: With an ENDS date in the table the parenthetical of a multi-grant cluster is what pushes REMAINING past
#: 120 columns, and `hpc budget` lists the grants; the bars repeat the text beside them. The last
#: entry has no bars.
_OVERVIEW_TIERS = ((True, BAR_WIDTH), (False, BAR_WIDTH), (False, BAR_NARROW), (False, 0))


def render_overview(
    snapshot: FleetSnapshot, *, detail: bool = False, now: datetime | None = None, width: int | None = None
) -> str:
    """One screen: what is running, what is free, what is left, and what needs attention.

    Jobs, budget and capacity answer three questions that are really one ("where can a job run
    now?"), and correlating three outputs by hand is where things get missed.
    """
    view_width = terminal_width(width)
    out = [c("HPC OVERVIEW", "bold")]

    alerts = alert_lines(snapshot, detail=detail, now=now, width=view_width)
    if alerts:
        out += ["", *alerts]

    compact = view_width < 100
    out.append("")
    if compact:  # 80 columns: no NEXT, no ENDS, no bars, and shorter cells, so that no cell wraps
        rows = [overview_row(s, now, compact=True) for s in snapshot.servers]
        rows = [row[:5] + row[6:8] for row in rows]
        headers = ["SERVER", "STATUS", "AGE", "RUN", "PEND", "FREE CAPACITY", "REMAINING"]
        align = "<<>>><<"
    for parentheses, bars in () if compact else _OVERVIEW_TIERS:
        rows = [overview_row(s, now, bars=bars, parentheses=parentheses) for s in snapshot.servers]
        headers = ["SERVER", "STATUS ", "AGE", "RUN", "PEND", "NEXT", "FREE CAPACITY", "REMAINING", "ENDS"]
        headers, rows, align = _without_empty_ends(headers, rows, "<<>>>><<<")
        if max(map(display_width, table(headers, rows, align=align).splitlines()), default=0) <= view_width:
            break
    out.append(table(headers, rows, align=align, width=view_width))
    counted, totals, caveat = job_totals(snapshot.servers, now)
    summary = f"{totals} across {len(counted)} server(s)" if counted else f"no job data from {len(rows)} server(s)"
    summary = "── " + summary
    if caveat:
        summary += f" · {caveat}"
    out.extend(c(line, "bold") for line in wrap(summary, view_width))

    if detail:
        for s in snapshot.servers:
            block = job_block(s, now=now, width=view_width)
            if block:
                out.append(block)
            if s.kind is not Kind.BOX and not _disabled(s):
                nodes = node_block(s, now, width=view_width)
                if nodes:
                    out.append(nodes)
            elif s.kind is Kind.BOX:
                out.append(render_gpus(FleetSnapshot(servers=[s]), now=now, width=view_width, users=False))
        out += ["", render_budget(snapshot, now=now, width=view_width)]  # every grant, as `hpc budget` prints them
    return fit_lines("\n".join(out), terminal_width(width))


def render_jobs(
    snapshot: FleetSnapshot, *, limit: int | None = JOB_LIMIT, now: datetime | None = None, width: int | None = None
) -> str:
    """Fleet-wide job overview: a counts table first, then per-server detail, then the total."""
    rows = []
    for s in snapshot.servers:
        run = s.capacity.jobs_running
        pend = s.capacity.jobs_pending
        sections = ["jobs", "gpus"] if s.kind is Kind.BOX else ["jobs"]
        state, _age = data_age(s, sections, now)
        # A failed refresh says so here; an unreachable server's error is already what `note_cell` returns.
        failed = state in (Freshness.FAILED, Freshness.NEVER) and s.reachable and not _disabled(s)
        error = (_section_status(s, sections[-1]) or SectionStatus()).error
        rows.append(
            [
                s.name,
                str(shown(s, "jobs", styled(str(run), "green") if run is not None else styled("?", "dim"), now=now)),
                str(shown(s, "jobs", styled(str(pend), "yellow") if pend is not None else styled("?", "dim"), now=now)),
                str(shown(s, "jobs", next_cell(s), now=now)),
                str(age_cell(s, sections, now)),
                " · ".join(filter(None, [note_cell(s), f"refresh failed: {error or 'no answer'}" if failed else ""])),
            ]
        )
    if not rows:
        return "no servers selected"

    out = [
        table(
            ["SERVER", "RUN", "PEND", "NEXT", "AGE", "NOTE"],
            rows,
            align="<>>>><",
            width=terminal_width(width),
        )
    ]
    for s in snapshot.servers:
        block = job_block(s, limit=limit, now=now, width=terminal_width(width), show_all="--all")
        if block:
            out.append(block)

    # The fleet total comes last: after paging through per-server detail the header table has scrolled away,
    # and the total is the number you actually leave with.
    counted, totals, caveat = job_totals(snapshot.servers, now)
    tail = [*totals.split(" · "), f"across {len(counted)} server(s)"] if counted else ["no job data"]
    boxes = [s for s in snapshot.servers if s.kind is Kind.BOX and has_data(s, "gpus", now)]
    used = sum(_box_usage(s).mine_mib for s in boxes)
    total = sum(_box_usage(s).total_mib for s in boxes)
    if total:
        tail.append(f"{mem_of(used, total)} GPU mem on workstations")
    # A scheduler estimate on any server beats a slot bound on another, as in `next_start`: "soonest
    # start" is only ever an estimate, and a bound is called what it is.
    starts = [next_start(s) for s in counted]
    estimates = [n for n, bound in starts if n is not None and not bound]
    bounds = [n for n, bound in starts if n is not None and bound]
    if estimates or bounds:
        soonest = min(estimates or bounds)
        label = "soonest start ~" if estimates else "next slot frees ~"
        tail.append(label + ("now" if soonest <= 0 else eta_short(soonest)))
    if caveat:
        tail.append(caveat)
    out.append("\n" + c("\n".join(wrap("── " + " · ".join(tail), terminal_width(width))), "bold"))
    return fit_lines("\n".join(out), terminal_width(width))


def render_nodes(snapshot: FleetSnapshot, *, now: datetime | None = None, width: int | None = None) -> str:
    """Per-node GPU/CPU occupancy for the clusters that opted in."""
    out = []
    for s in snapshot.servers:
        if s.nodes:
            out.append(node_block(s, now, width=terminal_width(width)))
        elif not s.reachable and s.error:
            out.append(f"● {s.name}: {c(ellipsize(s.error, TEXT_LONG), 'red')}")
        else:
            label = fresh_label(s, "nodes", now)
            read = has_data(s, "nodes", now) and s.node_partitions is not None
            out.append(f"● {s.name}: " + (f"0 nodes reported · nodes: {label}" if read else label))
    return fit_lines("\n".join(out), terminal_width(width))


#: The card table of a box. As in ``NODE_HEADERS`` the meter, the free memory and the tags need no
#: heading in a fixed-width table; the HTML page names them (``html.GPU_HEADERS``).
GPU_HEADERS = ["GPU", "", "", "MEM", "", "", ""]


def gpu_rows(s: ServerSnapshot) -> list[list[str]]:
    rows = []
    for card in s.gpus:
        used = card.mem_used_mib or 0
        total = card.mem_total_mib or 0
        free = max(0, total - used)
        frac = (used / total) if total else 0.0
        idle = card.severity is Severity.OK
        # Free to take: next to nothing in memory, nobody else's process on it, and not computing.
        taken = any(not p.mine for p in card.procs) or (card.util_pct or 0) > FREE_MAX_UTIL_PCT
        rows.append(
            [
                f"gpu{card.index}",
                str(bar(frac, *_CARD_BAR_STYLE.get(card.severity, ()))),
                f"{frac * 100:3.0f}%",
                mem_of(used, total),
                c(f"{gib(free)} free", "green" if idle else "dim"),
                f"util {card.util_pct if card.util_pct is not None else '?':>3}%",
                c("FREE", "green", "bold") if idle and not taken else "",
            ]
        )
    return rows


def render_gpus(snapshot: FleetSnapshot, *, now: datetime | None = None, width: int | None = None, users: bool = True) -> str:
    """Cards and processes on the interactive boxes — "is there a GPU free, and whose is the rest".

    ``users=False`` leaves out the per-user line: ``hpc -d`` prints this table under a job block that
    already names who else holds GPU memory.
    """
    out = []
    for s in snapshot.servers:
        where = "local" if s.local else (s.ssh or s.name)
        out.append("")
        out.append(f"● {s.name}  ({where}) · gpus: {fresh_label(s, 'gpus', now)}")
        if not s.gpus:
            out.append("   0 GPUs reported" if has_data(s, "gpus", now) else "   GPU information unavailable")
            continue
        out.append(table(GPU_HEADERS, gpu_rows(s), indent="   ", align="<<>>><<", width=terminal_width(width)))
        totals = _box_usage(s).all_user_totals
        if users and totals:
            out.append("   users: " + ", ".join(f"{u} {gib(m)}" for u, m, _ in totals))
    return fit_lines("\n".join(out), terminal_width(width))


#: How much of the RUNS OUT cell is printed, widest first: with the rate, without it, and only the
#: days left with the unit taken out of REMAINING (USAGE has it). ``budget_table`` takes the first that fits.
_RUNS_OUT_TIERS = ((True, True), (False, True), (False, False))


def budget_table(
    snapshot: FleetSnapshot,
    *,
    now: datetime | None = None,
    compact: bool = False,
    rate: bool = True,
    day: bool = True,
) -> tuple[list[str], list[list[str]]]:
    """Headers and rows of the per-grant table, shared by ``hpc budget``, ``hpc -d`` and the HTML page.

    One row per grant, plus a ``total`` row on a multi-grant cluster with the summed hours and the
    recomputed percentage (see ``quota_sum``). ``rate`` and ``day`` shorten the RUNS OUT cell (see
    ``budget_runs_out``); RUNS OUT and ENDS are left out when no row has anything in them.
    """
    today = (now or datetime.now()).date()
    rows = []
    for s in snapshot.servers:
        for i, b in enumerate(s.budgets):
            # Wide: the USAGE cell has the numbers, so REMAINING only says what a metered grant has
            # left ("no quota" where the site meters nothing). Narrow: there is no USAGE column.
            remaining = styled("no quota" if b.kind is BudgetKind.FAIRSHARE else "—")
            if compact or b.kind in (BudgetKind.QUOTA, BudgetKind.POOLED):
                remaining = _budget_remaining(b, s, unit=compact or day)
            usage = budget_usage(b, s)
            rows.append(
                [
                    s.name if i == 0 else "",
                    budget_grant(b, s),
                    str(shown(s, "budget", remaining, now=now)),
                    usage if _disabled(s) else str(shown(s, "budget", usage, now=now)),
                    str(budget_runs_out(b, today, rate=rate, day=day)) if has_data(s, "budget", now) else "",
                    "-" if _disabled(s) else str(budget_ends(b)),
                ]
            )
        q = quota_sum(s)
        if q is not None:
            used, limit, unit = q
            left = f"{amount_left(used, limit)} {(unit or '') if compact or day else ''}".rstrip()
            rows.append(
                [
                    "",
                    c("total (across grants)", "dim"),
                    str(shown(s, "budget", left, now=now)),
                    str(shown(s, "budget", _usage_meter(used, limit, unit, total_style(s)), now=now)),
                    "",
                    "-",
                ]
            )
    headers = ["SERVER", "GRANT", "REMAINING", "USAGE", "RUNS OUT", "ENDS"]
    if compact:
        headers = ["SERVER", "GRANT", "LEFT / STATUS", "RUNS OUT", "ENDS"]
        rows = [row[:3] + row[4:] for row in rows]
    headers, rows, _align = _without_empty_ends(headers, rows)
    return _without_empty_runs_out(headers, rows)


def render_budget(snapshot: FleetSnapshot, *, now: datetime | None = None, width: int | None = None) -> str:
    """What each server has left — quota, fairshare or disk; one row per grant, plus a total.

    A metered grant with a week of readings behind it also says when it runs out at that rate (RUNS
    OUT, beside the date the grant ENDS). Where the table is wider than the terminal that cell is
    shortened before anything wraps: first the rate goes, then the date, and where the column alone
    is what does not fit it becomes a line under the table.
    """
    view_width = terminal_width(width)
    compact = view_width < 100

    def fits(headers: list[str], rows: list[list[str]]) -> bool:
        return max(map(display_width, table(headers, rows).splitlines()), default=0) <= view_width

    for rate, day in _RUNS_OUT_TIERS:
        headers, rows = budget_table(snapshot, now=now, compact=compact, rate=rate, day=day)
        if "RUNS OUT" not in headers or fits(headers, rows):
            break
    runs_out: list[str] = []
    if "RUNS OUT" in headers and not fits(headers, rows):
        at = headers.index("RUNS OUT")
        narrow = headers[:at] + headers[at + 1 :], [row[:at] + row[at + 1 :] for row in rows]
        if fits(*narrow):
            today = (now or datetime.now()).date()
            runs_out = [
                f"{s.name} {b.grant or b.account or '?'} {budget_runs_out(b, today, rate=False, day=False)}"
                for s in snapshot.servers
                for b in s.budgets
                if b.runs_out is not None and b.burn_per_day is not None and has_data(s, "budget", now)
            ]
            headers, rows = narrow
    out = [table(headers, rows, width=view_width)]
    if runs_out:
        out.append("── runs out at the 7-day rate: " + " · ".join(runs_out))
    # One line for the ages (a budget is asked every 13 minutes, so most are minutes old), and one
    # line each for what a reader has to act on: a server whose budget could not be read.
    aged = []
    for s in snapshot.servers:
        state, age = freshness(s, "budget", now or datetime.now())
        if state in (Freshness.STALE, Freshness.FAILED) or (state is Freshness.OFFLINE and age is not None):
            aged.append(f"{s.name} {age_short(age)}" + (" !" if state is Freshness.FAILED else ""))
        if state not in (Freshness.CURRENT, Freshness.STALE, Freshness.NOT_CONFIGURED) and not _disabled(s):
            out.extend(wrap(f"{s.name}: {fresh_label(s, 'budget', now)}", view_width))
    if aged:
        out.extend(c(line, "dim") for line in wrap("── data age: " + " · ".join(aged), view_width))
    # The table and the alerts name a grant by its key; the account SLURM bills (what `--account`
    # takes) is listed here wherever it is a different string.
    accounts = [
        f"{s.name} " + ", ".join(f"{b.grant} = {b.account}" for b in named)
        for s in snapshot.servers
        if (named := [b for b in s.budgets if b.grant and b.account and b.grant != b.account])
    ]
    if accounts:
        out.extend(c(line, "dim") for line in wrap("── accounts: " + " · ".join(accounts), view_width))
    # How time is billed is a per-site footnote; it only helps when the view shows one site.
    if len(snapshot.servers) == 1 and snapshot.servers[0].accounting:
        out.append("\n" + c("\n".join(wrap(snapshot.servers[0].accounting, view_width)), "dim"))
    return fit_lines("\n".join(out), terminal_width(width))
