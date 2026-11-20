"""What is left to spend on a server — the one site-specific probe.

Every center invents its own quota tool (``myquota``, ``billing``, ``sshare``), so instead of a
Python branch per site there is a one-line shell contract per site, in the cluster YAML:

    budget_probe:  runs over ssh exactly as written, once per cluster -> prints one line
                   per account:
                     account=<name> used=<n> [limit=<n>] [unit=<s>]  (metered sites)
                     account=<name> fairshare=<0..1>                 (priority-scheduled sites)
                     account=* used=0 [unit=<s>]                     (sentinel: a listed account
                                                                      absent from the output has
                                                                      zero usage)

Lines join to the YAML's ``allocations:`` by exact account match; a line's ``limit=``/``unit=``
beat the YAML values. Accounts the YAML does not list get no budget row but are named
(``BudgetPlan.unlisted``, see ``unlisted_accounts``) — unless it lists none at all, then the probe's
own lines become the rows. An allocation with ``pool:`` instead of a limit becomes a used-only
POOLED row. A listed account with no line and no ``*`` sentinel is an ERROR, not zero: on sites
whose tool always prints every account, a missing row means the parse broke, and a silent 0 would
hide a spent grant. Only a probe whose tool omits rows for unused accounts prints the sentinel
(``sreport``, which prints no row for an account that has spent nothing, in the Vega and MUSICA
recipes). A tool that needs the account as an argument gets it written literally in the probe
line — the YAML names the account a few lines up.

One probe call per cluster is a hard property, not an optimization: several sites rate-limit
their quota tool (Meluxina's ``myquota`` prints an error and exits 1 when called again within
10 s), so a call per account would break exactly the multi-account clusters this contract exists for.

Four branches, in the order they are tried:

1. box            -> ``df -h $HOME``: a workstation has no grant, and a full shared home is what
                     stops everyone's runs.
2. ``budget_probe`` -> the account-keyed contract above (QUOTA / FAIRSHARE rows).
3. ``budget_cmd``   -> no machine-readable probe, so keep the last numeric line of the site tool's
                     own output verbatim (RAW). Better than showing nothing.
4. neither        -> NONE. Not an error: a server with no probe configured is a normal, working
                     (if sparse) row.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from .. import config
from ..config import Allocation, ClusterConfig
from ..model import Budget, BudgetKind, Kind, ServerSnapshot, Severity
from . import FIRST_IN_PIPE
from .ssh import ProbeResult

# No grant on a workstation; the shared, exhaustible resource is disk (a full home breaks everyone's
# runs).
DISK_CMD = f'df -h "$HOME" 2>/dev/null | tail -1; _compute_disk_df={FIRST_IN_PIPE}; test "$_compute_disk_df" -eq 0'

#: Consumed fraction at which a budget or a disk is worth an alert.
HIGH_FRAC = 0.9
#: Consumed fraction at which a metered grant is all but spent: its row and its ``budget_high`` alert turn CRIT.
CRIT_FRAC = 0.98
#: Fairshare bands: >= 0.5 "good", >= 0.15 "reduced", below that "low priority".
FAIRSHARE_OK = 0.5
FAIRSHARE_LOW = 0.15

_SIZE_UNITS = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4, "P": 1024**5}


# --------------------------------------------------------------------------- pure parsing
def parse_kv(text: str) -> dict[str, str]:
    """Parse a probe's ``key=value key=value`` output into a dict (ignores anything else it printed)."""
    out: dict[str, str] = {}
    for tok in text.replace("\n", " ").split():
        if "=" in tok:
            k, _, v = tok.partition("=")
            out[k.strip()] = v.strip()
    return out


def parse_size(token: str) -> float | None:
    """``df -h`` size token -> bytes. ``984G`` ``1.5T`` ``512M`` ``0`` (1024-based, as ``-h`` is)."""
    # The optional trailing "iB"/"B" covers `df -H` and sites that print GiB; the multiplier is
    # 1024-based either way because `df -h` is.
    m = re.fullmatch(r"([0-9]+(?:[.,][0-9]+)?)\s*([KMGTP])?i?B?", (token or "").strip(), re.IGNORECASE)
    if not m:
        return None
    return float(m.group(1).replace(",", ".")) * _SIZE_UNITS[(m.group(2) or "").upper()]


@dataclass(slots=True)
class DiskUsage:
    """One ``df -h`` line, in bytes. ``frac`` comes from df's own percentage, not from used/size."""

    used: float | None = None
    size: float | None = None
    avail: float | None = None
    frac: float | None = None


def _parse_df_line(line: str) -> DiskUsage | None:
    """One ``df -h`` data line, or ``None`` when the line does not have that shape.

    Column layouts differ (Linux: Size Used Avail Use% Mounted; macOS adds iused/ifree/%iused), so
    anchor on the first bare percentage rather than counting columns from either end. The three
    tokens before it must read as sizes, or be df's ``-`` for a size it does not know.
    """
    parts = line.split()
    i = next((j for j, tok in enumerate(parts) if re.fullmatch(r"\d+%", tok)), None)
    if i is None or i < 3 or any(token != "-" and parse_size(token) is None for token in parts[i - 3 : i]):
        return None
    size, used, avail = (parse_size(token) for token in parts[i - 3 : i])
    return DiskUsage(used=used, size=size, avail=avail, frac=int(parts[i].rstrip("%")) / 100)


def df_line(text: str) -> str | None:
    """The ``df -h`` data line in a probe's output: the first line with that shape. A line the
    login shell printed before it (a banner, a quota notice) is passed over."""
    return next((line for line in text.splitlines() if _parse_df_line(line) is not None), None)


def parse_df(text: str) -> DiskUsage | None:
    """Parse the ``df -h`` data line of a probe's output (see ``df_line``)."""
    line = df_line(text)
    return _parse_df_line(line) if line is not None else None


def parse_raw_line(text: str) -> str:
    """Last line carrying a digit, with box-drawing and column padding squeezed out.

    This is the fallback for a site whose tool prints a table no probe is written for: the last
    numeric row is usually the total.
    """
    return next(
        (re.sub(r"[\s│|]+", " ", ln).strip(" │|") for ln in reversed(text.splitlines()) if any(c.isdigit() for c in ln)),
        "",
    )


def parse_account_lines(text: str) -> tuple[list[dict[str, str]], dict[str, str] | None]:
    """Split a probe's output into per-account ``key=value`` rows.

    Returns ``(rows, star)``: one dict per ``account=<name>`` line in output order, plus the
    ``account=*`` sentinel row if one was printed. Parsed per line because a whole-text
    ``parse_kv`` would merge every row into one dict and silently keep only the last account.
    """
    rows: list[dict[str, str]] = []
    star: dict[str, str] | None = None
    for line in text.splitlines():
        kv = parse_kv(line)
        acct = kv.get("account")
        if not acct:
            continue
        if acct == "*":
            star = kv
        else:
            rows.append(kv)
    return rows, star


#: Row names a site tool prints that are not an account anyone was granted.
_NOT_AN_ACCOUNT = frozenset({"root", "total", "sum", "account"})


def unlisted_accounts(reported: Iterable[str], listed: Iterable[str]) -> list[str]:
    """The accounts a probe reported usage for that the cluster file does not list, in output order.

    This is how a newly granted project shows up: the site's tool prints it from the first day, and
    the join by account drops the row. The ``account=*`` sentinel never gets here
    (``parse_account_lines`` keeps it apart); a summary row (``root``, ``total``) or a token that is
    not a SLURM account name is left out.
    """
    known = set(listed)
    return [
        name
        for name in dict.fromkeys(reported)
        if name not in known and config.valid_account(name) and name.lower() not in _NOT_AN_ACCOUNT
    ]


# --------------------------------------------------------------------------- shared grants
def share_pools(servers: Iterable[ServerSnapshot]) -> list[tuple[ServerSnapshot, Budget]]:
    """Put on each grant that other sites draw on what those sites have used (``Budget.pool_used``), and
    bring ``frac`` and ``severity`` in line. Returns the rows it set, each with its server.

    A site draws on a grant through an allocation with ``pool: <owner>`` and the same account. Only a
    grant with such a site among ``servers`` is touched, so a call that sees part of the fleet leaves the
    rest as it was; a site whose usage could not be read counts as nothing, which the site's own row shows.
    """
    rows = list(servers)
    drawn: dict[tuple[str, str], float] = {}
    for s in rows:
        for b in s.budgets or []:
            if b.pool and b.account:
                known = b.used if b.kind is BudgetKind.POOLED and b.used is not None else 0.0
                drawn[(b.pool, b.account)] = drawn.get((b.pool, b.account), 0.0) + known
    owners: list[tuple[ServerSnapshot, Budget]] = []
    for s in rows:
        for b in s.budgets or []:
            others = drawn.get((s.name, b.account or ""))
            if others is None or b.kind is not BudgetKind.QUOTA or b.used is None or b.limit is None:
                continue
            b.pool_used = others
            b.frac = ((b.used + others) / b.limit) if b.limit else 0.0
            b.severity = budget_severity(b)
            owners.append((s, b))
    return owners


# --------------------------------------------------------------------------- severity
def fraction_severity(kind: BudgetKind, frac: float) -> Severity:
    """How alarming a consumed fraction is: WARN from ``HIGH_FRAC``, CRIT from ``CRIT_FRAC`` for a grant.
    A full disk stays WARN. The budget row and its ``budget_high`` or ``disk_high`` alert both read this."""
    if frac >= CRIT_FRAC and kind is not BudgetKind.DISK:
        return Severity.CRIT
    return Severity.WARN if frac >= HIGH_FRAC else Severity.OK


def budget_severity(b: Budget) -> Severity:
    """How alarming a budget is, decided here once; renderers only read the enum."""
    if b.grant_state == "expired":
        return Severity.CRIT
    if b.kind in (BudgetKind.QUOTA, BudgetKind.DISK) and b.frac is not None:
        return fraction_severity(b.kind, b.frac)
    if b.kind is BudgetKind.FAIRSHARE and b.fairshare is not None:
        if b.fairshare < FAIRSHARE_LOW:
            return Severity.WARN
        return Severity.OK if b.fairshare >= FAIRSHARE_OK else Severity.INFO
    if b.kind is BudgetKind.RAW:
        return Severity.INFO
    if b.kind is BudgetKind.POOLED:  # used only: the pool's owner row carries the limit and the alerts
        return Severity.OK
    return Severity.UNKNOWN


# --------------------------------------------------------------------------- plan and interpret
def _seed(name: str | None, alloc: Allocation | None, today: date | None) -> Budget:
    """A Budget carrying one grant's identity half (name, account, end date, YAML limit/unit)
    before any probing. The probe's output fills in the usage half."""
    b = Budget()
    if alloc is not None:
        b.grant = name
        b.account = alloc.account
        b.ends = alloc.ends
        b.days_left = config.days_left(alloc, today)
        b.grant_state = config.allocation_state(alloc, today)
        b.resets = alloc.resets
        b.current = alloc.current
        b.unit = alloc.units
        b.limit = alloc.limit
        b.pool = alloc.pool
    return b


#: How to read the output of a plan's command. Kept as a plain string rather than the branch order
#: above so that the plan can be carried across a batched round-trip and interpreted afterward.
DISK, PROBE, RAW, NOTHING = "disk", "probe", "raw", "nothing"


@dataclass(slots=True)
class BudgetPlan:
    """What to run for one server's budget, and the half-filled ``Budget`` rows waiting for output.

    Splitting "decide what to ask" from "read the answer" is what lets the collector fold the budget
    into one ssh round-trip with the queue and node probes: it takes ``command`` from here, hands the
    section back to ``interpret``, and the branch logic below stays in a single place.
    ``command is None`` means there is nothing to run and ``budgets`` is already final.
    """

    budgets: list[Budget]
    command: str | None = None
    mode: str = NOTHING
    #: Filled by ``interpret``: accounts the probe printed a row for that ``allocations:`` does not
    #: list. They get no budget row; the collector keeps the names (``ServerSnapshot.unlisted_accounts``).
    unlisted: list[str] = field(default_factory=list)


def _finalize(b: Budget) -> Budget:
    """Stamp a budget as answered: severity computed once, and when the answer was obtained."""
    b.severity = budget_severity(b)
    b.probed_at = datetime.now(timezone.utc)
    return b


def plan(cfg: ClusterConfig, *, today: date | None = None) -> BudgetPlan:
    """Decide what to ask this server about its budget — the four branches, no I/O."""
    seeded = [_seed(n, a, today) for n, a in config.select_allocations(cfg)] or [Budget()]

    if config.is_disabled(cfg):
        for b in seeded:
            b.note = cfg.status_note or cfg.status or "disabled"
        return BudgetPlan([_finalize(b) for b in seeded])

    # 1. a box: disk headroom is the budget.
    if cfg.kind is Kind.BOX:
        return BudgetPlan([Budget()], DISK_CMD, DISK)

    # 2. the machine-readable site probe — one call, one seeded row per allocation.
    if cfg.budget_probe:
        return BudgetPlan(seeded, cfg.budget_probe, PROBE)

    # 3. only a human-readable command: keep its last numeric line verbatim (cluster-level, no grant).
    if cfg.budget_cmd:
        return BudgetPlan([Budget()], cfg.budget_cmd, RAW)

    # 4. nothing configured — a normal, sparse row per grant. The grants still come from the file, so
    #    their end dates reach the ENDS column and the expiry alerts without a reading behind them.
    for b in seeded:
        b.kind = BudgetKind.NONE
        b.note = "no probe configured"  # the words the terminal views print for this row
    return BudgetPlan([_finalize(b) for b in seeded])


def _number(text: str) -> float:
    """A probe's number. ``nan`` and ``inf`` parse as floats but are no reading, so they raise
    ``ValueError`` like any other text that is not a number."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"not a finite number: {text}")
    return value


def _fill(b: Budget, row: dict[str, str]) -> None:
    """One account's output row -> its Budget. Row values beat the YAML seeds; the YAML fills gaps."""
    b.raw = " ".join(f"{k}={v}" for k, v in row.items())
    try:
        if "used" in row:
            b.used = _number(row["used"])
            if "limit" in row:
                b.limit = _number(row["limit"])
            b.unit = row.get("unit") or b.unit
            if b.limit is None and b.pool is not None:
                b.kind = BudgetKind.POOLED
            elif b.limit is None:
                b.kind = BudgetKind.ERROR
                b.note = f"account {b.account}: no limit= on the line and no `limit:` in the cluster file"
            else:
                b.kind = BudgetKind.QUOTA
                b.frac = (b.used / b.limit) if b.limit else 0.0
        elif "fairshare" in row:
            b.fairshare = _number(row["fairshare"])
            b.kind = BudgetKind.FAIRSHARE
        else:
            b.kind = BudgetKind.ERROR
            b.note = "row has neither used= nor fairshare="
    except ValueError:
        b.kind = BudgetKind.ERROR
        b.note = "unparseable number in: " + b.raw


def interpret(p: BudgetPlan, res: ProbeResult) -> list[Budget]:
    """Fill in the planned budgets from the output their command produced. Never raises."""
    if p.mode == DISK:
        b = p.budgets[0]
        line = df_line(res.stdout)
        d = _parse_df_line(line) if line is not None else None
        if d is None:
            b.kind = BudgetKind.ERROR
            b.note = res.error_line or "df returned nothing"
        else:
            b.kind = BudgetKind.DISK
            b.used, b.limit, b.free, b.frac, b.unit = d.used, d.size, d.avail, d.frac, "bytes"
            b.raw = line.strip()
        return [_finalize(b)]

    if p.mode == RAW:
        b = p.budgets[0]
        line = parse_raw_line(res.text)
        b.kind = BudgetKind.RAW if line else BudgetKind.ERROR
        b.raw = line or None
        b.note = None if line else (res.error_line or "no output")
        return [_finalize(b)]

    if p.mode != PROBE:  # NOTHING plans never reach here (command is None), but stay total.
        return [_finalize(b) for b in p.budgets]

    rows, star = parse_account_lines(res.text)
    # A probe that printed text but not one account= line is passing on the site tool's own
    # message (Meluxina's rate limiter). In a batched round-trip each section's stderr is dropped,
    # so that text is the only place the real reason survives — it beats "no usage row".
    message = "" if rows else next((ln.strip() for ln in res.text.splitlines() if ln.strip()), "")
    by_account: dict[str, dict[str, str]] = {}
    for row in rows:
        by_account.setdefault(row["account"], row)

    if not any(b.account for b in p.budgets):
        # The YAML lists no allocations, so the probe's own rows define the view.
        if not rows:
            b = p.budgets[0]
            b.kind = BudgetKind.ERROR
            b.note = res.error_line or "probe printed no account= lines"
            b.raw = res.text[:200]
            return [_finalize(b)]
        out = []
        for row in rows:
            b = Budget()
            b.grant = b.account = row["account"]
            _fill(b, row)
            out.append(_finalize(b))
        return out

    # Metered rows only: a fairshare line is an association, not a grant, and a site lists lanes
    # nobody was granted anything on (a lane every user carries, such as a site-wide low-priority
    # account), which the cluster file leaves out.
    metered = [account for account, row in by_account.items() if "used" in row]
    p.unlisted = unlisted_accounts(metered, [b.account for b in p.budgets if b.account])
    for b in p.budgets:
        row = by_account.get(b.account or "")
        if row is not None:
            _fill(b, row)
        elif star is not None:
            # The probe declared "absent row = unused account": its tool omits rows for unused accounts.
            b.used = 0.0
            b.unit = star.get("unit") or b.unit
            if b.limit is None and b.pool is not None:
                b.kind = BudgetKind.POOLED
            elif b.limit is None:
                b.kind = BudgetKind.ERROR
                b.note = f"account {b.account}: no `limit:` in the cluster file"
            else:
                b.kind = BudgetKind.QUOTA
                b.frac = 0.0
            b.raw = "no row for this account; account=* sentinel -> used=0"
        else:
            b.kind = BudgetKind.ERROR
            b.note = res.error_line or message or f"no usage row for account {b.account}"
            b.raw = res.text[:200]
        _finalize(b)
    return p.budgets
