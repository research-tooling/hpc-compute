"""Budget readings over time: ``budget_history.jsonl`` next to the cache file.

The cache keeps one snapshot, so on its own the tool can say how much of a grant is used and never
how fast it is going. This file is the missing half: one JSON line per reading of a metered grant,

    {"t": "<UTC ISO>", "server": "cluster-a", "account": "acct1", "used": 250.0, "limit": 1000.0, "unit": "gpu-h"}

appended when a budget probe answered — never by a probe of its own. ``burn`` turns the last week of
those lines into a rate per day and the date the grant is empty at that rate; ``attach`` writes both
onto the ``Budget`` rows of a snapshot so a renderer reads them without opening a file.

The file is bounded three ways: a reading equal to the account's last one is skipped for 6 h (the
timer probes every 15 minutes and ``sreport`` lags an hour), lines older than 180 days are dropped
once the file passes ``PRUNE_BYTES``, and a reader takes only the tail it needs.

Like the cache, this is never allowed to be a failure mode: a missing, unreadable or half-written
file reads as "no history", and a line that does not parse is skipped.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from . import cache
from .model import Budget, BudgetKind, ServerSnapshot, epoch

HISTORY_NAME = "budget_history.jsonl"

#: An unchanged reading is written again only after this long, so a flat week is ~28 lines, not 672.
DEDUPE_S = 6 * 3600
#: Lines older than this are dropped when the file is pruned.
KEEP_DAYS = 180
#: The file is pruned once it is larger than this (a line is ~130 bytes).
PRUNE_BYTES = 2 * 1024 * 1024
#: How often ``record`` asks for the cache lock before it gives its readings up. Each attempt waits
#: up to the lock's own timeout, so a recorder queued behind several others still gets its turn.
RECORD_ATTEMPTS = 3
#: ``burn`` looks this far back, and needs readings at least ``MIN_SPAN_S`` apart inside that.
WINDOW_DAYS = 7
MIN_SPAN_S = 24 * 3600
#: A grant with no ``ends`` date is "running out" when the projection lands inside this many days.
RUNS_OUT_SOON_DAYS = 14
#: A projection further out than this is not a date worth showing (and overflows ``date`` for a tiny rate).
_MAX_PROJECTION_DAYS = 3650
#: How much of the file's end a reader takes first; doubled until it reaches back far enough.
_TAIL_BYTES = 256 * 1024


@dataclass(slots=True, frozen=True)
class Point:
    """One reading of one account."""

    t: datetime
    server: str
    account: str
    used: float
    limit: float | None = None
    unit: str | None = None


@dataclass(slots=True, frozen=True)
class Burn:
    """How fast an account is being spent: ``per_day`` in the account's own unit, over the readings
    from ``since`` on. ``runs_out`` is the day ``limit`` is reached at that rate — ``None`` when the
    rate is not positive, when there is no limit, or when the day is more than ten years away."""

    per_day: float
    runs_out: date | None
    since: datetime
    points: int


def history_path(cache_file: Path | None = None) -> Path:
    """The history file belonging to a cache file (default: the one ``cache.cache_path()`` names, so
    ``$XDG_STATE_HOME`` moves both)."""
    return (cache_file or cache.cache_path()).with_name(HISTORY_NAME)


# --------------------------------------------------------------------------- read
def _parse(line: bytes) -> Point | None:
    try:
        doc = json.loads(line)
        limit = doc.get("limit")
        if not all(math.isfinite(float(value)) for value in (doc["used"], limit) if value is not None):
            return None  # Python's JSON reads NaN and Infinity, which are no reading
        return Point(
            t=datetime.fromisoformat(doc["t"]),
            server=str(doc["server"]),
            account=str(doc["account"]),
            used=float(doc["used"]),
            limit=float(limit) if limit is not None else None,
            unit=doc.get("unit"),
        )
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def read(path: Path | None = None, since: datetime | None = None) -> list[Point]:
    """The readings from ``since`` on (all of them when ``None``), oldest first. ``[]`` for no file.

    Lines are in the order they were appended, so only the end of the file is read: the tail is
    doubled until its first line is older than ``since`` or the whole file is in hand.
    """
    p = path or history_path()
    try:
        with p.open("rb") as fh:
            size = fh.seek(0, os.SEEK_END)
            want = size if since is None else min(size, _TAIL_BYTES)
            while True:
                fh.seek(size - want)
                lines = fh.read().split(b"\n")
                if want < size:
                    lines = lines[1:]  # the first one started before the tail
                points = [point for line in lines if line.strip() and (point := _parse(line)) is not None]
                if want >= size or (since is not None and points and epoch(points[0].t) < epoch(since)):
                    break
                want = min(size, want * 2)
    except OSError:
        return []
    if since is not None:
        points = [point for point in points if epoch(point.t) >= epoch(since)]
    return points


# --------------------------------------------------------------------------- write
def _line(point: Point) -> str:
    doc = {
        "t": point.t.astimezone(timezone.utc).isoformat(),
        "server": point.server,
        "account": point.account,
        "used": point.used,
        "limit": point.limit,
        "unit": point.unit,
    }
    return json.dumps(doc, ensure_ascii=False) + "\n"


def append(points: Sequence[Point], path: Path | None = None) -> int:
    """Add readings to the file and return how many were written.

    One transaction under the cache's write lock: read each account's last line, skip a reading that
    repeats it within ``DEDUPE_S``, write the rest with a single ``O_APPEND`` write, prune.
    """
    if not points:
        return 0
    p = path or history_path()
    # The lock is named after the cache file beside the history, so this is the cache's own lock.
    with cache._write_lock(p.with_name(cache.cache_path().name)):
        oldest = min(points, key=lambda point: epoch(point.t)).t
        last = {(was.server, was.account): was for was in read(p, since=oldest - timedelta(seconds=DEDUPE_S))}
        fresh: list[Point] = []
        for point in points:
            was = last.get((point.server, point.account))
            repeat = was is not None and was.used == point.used and was.limit == point.limit
            if repeat and 0 <= epoch(point.t) - epoch(was.t) < DEDUPE_S:
                continue
            fresh.append(point)
            last[(point.server, point.account)] = point
        if not fresh:
            return 0
        fd = os.open(p, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, "".join(_line(point) for point in fresh).encode("utf-8"))
            size = os.fstat(fd).st_size
        finally:
            os.close(fd)
        if size > PRUNE_BYTES:
            _prune(p, max(fresh, key=lambda point: epoch(point.t)).t)
    return len(fresh)


def _prune(p: Path, now: datetime) -> None:
    """Drop the lines older than ``KEEP_DAYS``, replacing the file atomically. Called under the lock.

    Lines are appended in time order, so the first one says whether anything is old enough to drop.
    When it is not, nothing else is read: a file that is large without holding old lines costs one
    line per append. A first line that does not parse is dropped with the old ones.
    """
    cutoff = epoch(now) - KEEP_DAYS * 86400
    with p.open("rb") as fh:
        first = _parse(fh.readline())
    if first is not None and epoch(first.t) >= cutoff:
        return
    kept = [point for point in read(p) if epoch(point.t) >= cutoff]
    cache.replace_file(p, lambda fh: fh.writelines(_line(point) for point in kept))


def record(server: str, budgets: Iterable[Budget], path: Path | None = None) -> int:
    """Append the readings of the metered grants among ``budgets`` — the rows a budget probe has just
    answered. A site that draws on another site's grant is recorded too, with no limit: its rate is
    part of the rate that grant is spent at. Fairshare, disk, raw and error rows carry no hours and are
    left out.

    Never raises: a history that cannot be written must not fail the probe that produced the numbers.
    A lock held by another recorder is waited for up to ``RECORD_ATTEMPTS`` times; readings that are
    still not written are named in a warning on stderr.
    """
    points = [
        Point(b.probed_at or datetime.now(timezone.utc), server, b.account, b.used, b.limit, b.unit)
        for b in budgets
        if b.account
        and b.used is not None
        and ((b.kind is BudgetKind.QUOTA and b.limit is not None) or b.kind is BudgetKind.POOLED)
    ]
    failure: OSError | None = None
    for _attempt in range(RECORD_ATTEMPTS):
        try:
            return append(points, path)
        except TimeoutError as exc:  # another recorder or a claim holds the cache lock
            failure = exc
        except OSError as exc:  # unwritable state directory: waiting does not help
            failure = exc
            break
    print(
        f"warning: {len(points)} budget reading(s) of {server} not written to {path or history_path()}: {failure}",
        file=sys.stderr,
    )
    return 0


# --------------------------------------------------------------------------- burn rate
def burn(points: Sequence[Point], now: datetime, window_days: int = WINDOW_DAYS) -> Burn | None:
    """The rate one account was spent at over the last ``window_days``, and when it is empty at that rate.

    ``points`` are one account's readings. ``None`` unless at least two of them, ``MIN_SPAN_S`` apart,
    fall in the window. A reading lower than the one before it is a counter reset (Meluxina's quota
    starts again every month): only the readings from the last reset on are used.
    """
    cutoff = epoch(now) - window_days * 86400
    window = sorted((point for point in points if epoch(point.t) >= cutoff), key=lambda point: epoch(point.t))
    start = max((i for i in range(1, len(window)) if window[i].used < window[i - 1].used), default=0)
    window = window[start:]
    if len(window) < 2:
        return None
    first, last = window[0], window[-1]
    span_s = epoch(last.t) - epoch(first.t)
    if span_s < MIN_SPAN_S:
        return None
    per_day = (last.used - first.used) / (span_s / 86400)
    runs_out = None
    if per_day > 0 and last.limit is not None:
        days = max(0.0, last.limit - last.used) / per_day
        if days <= _MAX_PROJECTION_DAYS:
            runs_out = (last.t + timedelta(days=days)).date()
    return Burn(per_day=per_day, runs_out=runs_out, since=first.t, points=len(window))


def attach(servers: Iterable[ServerSnapshot], now: datetime | None = None, path: Path | None = None) -> None:
    """Fill ``Budget.burn_per_day`` and ``Budget.runs_out`` on every metered grant of ``servers`` from
    the history file (and clear them on every other row). A grant that other sites among ``servers``
    draw on is spent at the sum of all their rates, and is empty when the limit less everybody's usage
    (``Budget.pool_used``) is gone at that rate. Reads one file, never raises."""
    rows = list(servers)
    clock = now or datetime.now(timezone.utc)
    metered = any(b.kind is BudgetKind.QUOTA and b.account for s in rows for b in s.budgets or [])
    drawing: dict[tuple[str, str], list[tuple[str, str | None]]] = {}  # (owner, account) -> [(site, unit)]
    for s in rows:
        for b in s.budgets or []:
            if b.kind is BudgetKind.POOLED and b.pool and b.account:
                drawing.setdefault((b.pool, b.account), []).append((s.name, b.unit))
    by_account: dict[tuple[str, str], list[Point]] = {}
    if metered:
        for point in read(path, since=clock - timedelta(days=WINDOW_DAYS)):
            by_account.setdefault((point.server, point.account), []).append(point)
    for s in rows:
        for b in s.budgets or []:
            # Same unit only: a registry that switches an account's unit (core-h to GPU-h) leaves
            # readings behind that are not on the row's scale.
            points = [p for p in by_account.get((s.name, b.account or ""), []) if p.unit == b.unit]
            rate = burn(points, clock) if b.kind is BudgetKind.QUOTA else None
            b.burn_per_day = rate.per_day if rate is not None else None
            b.runs_out = rate.runs_out if rate is not None else None
            sites = drawing.get((s.name, b.account or "")) if b.kind is BudgetKind.QUOTA else None
            if not sites or b.used is None or b.limit is None:
                continue
            # The sites whose readings do not span a day yet add nothing: the rate is then a lower bound.
            theirs = [
                burn([p for p in by_account.get((site, b.account or ""), []) if p.unit == unit], clock)
                for site, unit in sites
            ]
            rates = [r.per_day for r in (rate, *theirs) if r is not None]
            if not rates:
                continue
            b.burn_per_day, b.runs_out = sum(rates), None
            if b.burn_per_day > 0:
                days = max(0.0, b.limit - b.spent) / b.burn_per_day
                if days <= _MAX_PROJECTION_DAYS:
                    b.runs_out = (clock + timedelta(days=days)).date()


def runs_out_early(b: Budget, today: date | None = None) -> bool:
    """Whether the grant is empty, at the measured rate, before it ends — or, for a grant with no
    ``ends`` date, within ``RUNS_OUT_SOON_DAYS`` of ``today`` (default: the day the budget was read).
    A quota that refills monthly is empty early only when that happens before the first of next month
    (and before the grant ends): after the refill the projection no longer holds."""
    if b.runs_out is None:
        return False
    day = today or (b.probed_at.date() if b.probed_at is not None else date.today())
    if b.resets == "monthly":
        refill = date(day.year + day.month // 12, day.month % 12 + 1, 1)
        return b.runs_out < refill and (b.ends is None or b.runs_out < b.ends)
    if b.ends is not None:
        return b.runs_out < b.ends
    return (b.runs_out - day).days <= RUNS_OUT_SOON_DAYS
