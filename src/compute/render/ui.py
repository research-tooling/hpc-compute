"""Terminal presentation helpers: aligned tables, restrained color, compact value formatting.

The servers report different things (a metered grant reports node-hours, an unmetered site only a
fairshare factor, a GPU workstation neither and only runs out of disk), so every backend is
normalized into the same columns by one table renderer before it reaches the screen.

Color is not hard-wired to ``isatty()``. ``hpc --color`` sets the mode explicitly, and the two
conventional environment variables are honored, in this order:

    --color always|never   >   FORCE_COLOR   >   NO_COLOR   >   isatty()

The flag always wins; ``FORCE_COLOR`` outranks ``NO_COLOR`` so a snapshot job can force escapes into
a file that a stray ``NO_COLOR`` in the environment would otherwise strip.
"""

from __future__ import annotations

import math
import os
import re
import sys
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import zip_longest

_ANSI = {"dim": "2", "bold": "1", "red": "31", "yellow": "33", "green": "32", "cyan": "36"}

#: "auto" | "always" | "never" — set once from the command line by ``cli.main``.
_MODE = "auto"


def set_color_mode(mode: str) -> None:
    """Record what ``--color`` asked for. Anything unknown is treated as ``auto``."""
    global _MODE
    _MODE = mode if mode in ("auto", "always", "never") else "auto"


def color_mode() -> str:
    return _MODE


@contextmanager
def plain_color():
    """Force color off while the terminal's cell builders are borrowed by a view that styles text
    its own way (the HTML page, ``hpc watch``), then restore the caller's mode. Both may run from a
    TTY, where ``--color auto`` turns color on, and an escape sequence in a cell would show as literal garbage."""
    global _MODE
    mode, _MODE = _MODE, "never"
    try:
        yield
    finally:
        _MODE = mode


def use_color() -> bool:
    """Whether to emit escapes at all — see the precedence order in the module docstring."""
    if _MODE == "always":
        return True
    if _MODE == "never":
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty()


def c(text: str, *styles: str) -> str:
    if not styles or not use_color():
        return text
    codes = ";".join(_ANSI[s] for s in styles if s in _ANSI)
    return f"\033[{codes}m{text}\033[0m" if codes else text


#: One SGR escape sequence (color, bold, reset): what ``c`` emits and what takes no cell on screen.
_SGR = re.compile(r"\x1b\[[0-9;]*m")
_RESETS = ("\x1b[0m", "\x1b[m")


def _char_width(char: str) -> int:
    """Terminal cells of one character: a combining mark none, a wide or full-width one (CJK, most emoji) two."""
    if unicodedata.category(char) in ("Mn", "Me"):
        return 0
    return 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1


def _tokens(text: str) -> Iterator[tuple[str, bool]]:
    """``(token, is_escape)`` in order: each SGR sequence whole, every other character on its own."""
    pos = 0
    for match in _SGR.finditer(text):
        yield from ((char, False) for char in text[pos : match.start()])
        yield match.group(), True
        pos = match.end()
    yield from ((char, False) for char in text[pos:])


def display_width(text: str) -> int:
    """How many terminal cells ``text`` takes. Every width the renderers compute is this one, so a
    colored, accented or East Asian cell lines up with a plain one."""
    return sum(_char_width(token) for token, escape in _tokens(text) if not escape)


@dataclass(frozen=True, slots=True)
class Cell:
    """A cell's text in runs, each with the styles it is drawn in.

    ``str()`` is what the terminal prints (escapes only while color is on), ``hpc watch`` draws the
    same runs in Rich, and ``text`` is the plain text the HTML page shows: the views color a cell
    from one description of it instead of deciding the color each on its own."""

    runs: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def text(self) -> str:
        return "".join(run for run, _styles in self.runs)

    def __str__(self) -> str:
        return "".join(c(run, *styles) for run, styles in self.runs)

    def __add__(self, other: Cell | str) -> Cell:
        return Cell(self.runs + _as_cell(other).runs)

    def __radd__(self, other: str) -> Cell:
        return Cell(_as_cell(other).runs + self.runs)

    def sub(self, pattern: str, replacement: str) -> Cell:
        """``re.sub`` on the text of each run; a match is never looked for across two runs."""
        return Cell(tuple((re.sub(pattern, replacement, run), styles) for run, styles in self.runs))


def styled(text: str, *styles: str) -> Cell:
    """A cell of one run."""
    return Cell(((text, styles),) if text else ())


def _as_cell(value: Cell | str) -> Cell:
    return value if isinstance(value, Cell) else styled(value)


#: A run of the whitespace ``textwrap`` breaks at, or a run of anything else.
_WRAP_CHUNK = re.compile(r"[\t\n\x0b\x0c\r ]+|[^\t\n\x0b\x0c\r ]+")


def _wrap_spans(plain: str, width: int, *, break_long_words: bool = True) -> list[tuple[int, int]]:
    """Where ``textwrap.wrap`` would break ``plain`` (spaces dropped at a break, a word wider than a
    line cut to fill it), counted in terminal cells: ``(start, end)`` index ranges, one per line."""
    chunks = [(m.start(), m.end()) for m in _WRAP_CHUNK.finditer(plain)]
    chunks.reverse()
    lines: list[tuple[int, int]] = []
    while chunks:
        line: list[tuple[int, int]] = []
        used = 0
        if lines and plain[chunks[-1][0]].isspace():
            chunks.pop()
        while chunks:
            start, end = chunks[-1]
            cells = display_width(plain[start:end])
            if used + cells > width:
                break
            line.append(chunks.pop())
            used += cells
        if chunks and display_width(plain[slice(*chunks[-1])]) > width:
            start, end = chunks[-1]
            if break_long_words:
                cut, room = start, width - used if width >= 1 else 1
                while cut < end and _char_width(plain[cut]) <= room:
                    room -= _char_width(plain[cut])
                    cut += 1
                if cut == start and not line:
                    cut += 1  # a wide character in a one-cell line: it goes on a line of its own
                if cut > start:
                    line.append((start, cut))
                    chunks[-1] = (cut, end)
            elif not line:
                line.append(chunks.pop())
        if line and plain[line[-1][0] : line[-1][1]].isspace():
            line.pop()
        if line:
            lines.append((line[0][0], line[-1][1]))
    return lines


def wrap(text: str, width: int, *, break_long_words: bool = True) -> list[str]:
    """``textwrap.wrap`` of plain text, with the width counted in terminal cells."""
    return [text[start:end] for start, end in _wrap_spans(text, width, break_long_words=break_long_words)]


def _split_visible(text: str, width: int) -> list[str]:
    """Wrap at word boundaries to ``width`` cells while retaining ANSI styling and all non-space content."""
    if width < 1 or display_width(text) <= width:
        return [text]
    characters: list[tuple[str, str]] = []
    active = ""
    for token, escape in _tokens(text):
        if escape:
            active = "" if token in _RESETS else active + token
        else:
            characters.append((token, active))
    plain = "".join(char for char, _ in characters)
    result = []
    for start, end in _wrap_spans(plain, width):
        styled_line, last_style = "", ""
        for char, style in characters[start:end]:
            if style != last_style:
                styled_line += ("\033[0m" if last_style else "") + style
                last_style = style
            styled_line += char
        result.append(styled_line + ("\033[0m" if last_style else ""))
    return result or [""]


def table(headers: list[str], rows: list[list[str]], *, align: str = "", indent: str = "", width: int | None = None) -> str:
    """Render an aligned table, wrapping cells when ``width`` constrains the terminal.

    ``width`` is optional: HTML uses the same row builders but has its own responsive
    table, while terminal callers pass their actual screen width.  Content is wrapped, never cut.
    """
    if not rows:
        return ""
    cols = len(headers)
    widths = [display_width(h) for h in headers]
    for r in rows:
        for i in range(cols):
            widths[i] = max(widths[i], display_width(str(r[i])) if i < len(r) else 0)
    align = (align + "<" * cols)[:cols]

    available = None if width is None else width - display_width(indent) - 2 * (cols - 1)
    if available is not None and available >= sum(display_width(h) for h in headers):
        fixed = {
            "SERVER",
            "NODE",
            "JOBID",
            "PID",
            "GPU",
            "STATE",
            "STATUS",
            "AGE",
            "RUN",
            "PEND",
            "TIME",
            "NODES",
            "STARTS",
            "QUEUE",
            "NEXT",
        }
        minimums = [
            min(widths[i], max(display_width(h), 24)) if h.strip() in fixed else display_width(h)
            for i, h in enumerate(headers)
        ]
        if sum(minimums) > available:
            minimums = [display_width(h) for h in headers]
        demand = [max(0, w - m) for w, m in zip(widths, minimums, strict=True)]
        spare = available - sum(minimums)
        widths = minimums.copy()
        # Share remaining space among flexible columns. Identifiers and small counters already
        # have their natural width, so long descriptions cannot split a server name into pieces.
        while spare > 0 and any(demand):
            for i in range(cols):
                if spare and demand[i]:
                    widths[i] += 1
                    demand[i] -= 1
                    spare -= 1

    def fmt(cell: str, i: int) -> str:
        pad = widths[i] - display_width(cell)
        return (" " * pad + cell) if align[i] == ">" else (cell + " " * pad)

    out = [indent + c("  ".join(fmt(h, i) for i, h in enumerate(headers)).rstrip(), "dim")]
    for r in rows:
        cells = [str(r[i]) if i < len(r) else "" for i in range(cols)]
        wrapped = [_split_visible(cell, widths[i]) for i, cell in enumerate(cells)]
        for line in zip_longest(*wrapped, fillvalue=""):
            out.append(indent + "  ".join(fmt(x, i) for i, x in enumerate(line)).rstrip())
    return "\n".join(out)


def fit_lines(text: str, width: int) -> str:
    """Keep long diagnostic and summary lines inside the same bounds as their tables."""
    return "\n".join(part for line in text.split("\n") for part in _split_visible(line, width))


def finite(*values: float | None) -> bool:
    """Whether every value is a number other than ``nan`` and ``±inf`` (``None`` is not one, nor an
    integer too large for a float)."""
    try:
        return all(value is not None and math.isfinite(value) for value in values)
    except OverflowError:
        return False


def share_of(part: float, whole: float) -> float | None:
    """``part / whole``, or ``None`` where there is no share to show: a whole of 0 or less, or a
    number that is not finite (an old cache file may hold ``nan`` or ``inf``)."""
    if not finite(part, whole) or whole <= 0:
        return None
    return part / whole


def gauge_cells(share: float, width: int) -> int:
    """How many of ``width`` cells a share fills: all of them only for the whole (1 or more), none
    only for nothing (0 or less) or a share that is not a finite number, and in between rounded, but
    never to either end."""
    if not math.isfinite(share) or share <= 0:
        return 0
    if share >= 1:
        return width
    return min(width - 1, max(1, round(share * width)))


def _meter(share: float, styles: tuple[str, ...], width: int) -> Cell:
    filled = gauge_cells(share, width)
    return styled("█" * filled, *styles) + styled("░" * (width - filled), "dim")


def bar(frac: float, *styles: str, width: int = 10) -> Cell:
    """A meter of the share used, its filled cells in ``styles``: the color the caller's quantity
    has by its severity."""
    return _meter(frac, styles, width)


def gauge(left: float, *styles: str, width: int = 8) -> Cell:
    """A meter of what is left, the mirror of ``bar``: full when nothing is used, empty when nothing
    remains. The caller passes the color, which is the one the same quantity has elsewhere."""
    return _meter(left, styles, width)


def human_h(n: float) -> str:
    """Hours with a compact magnitude suffix: ``1000`` -> ``1.0k``, ``5e8`` -> ``500M``, ``1e9`` -> ``1.0G``;
    ``?`` for a number that is not finite."""
    if not finite(n):
        return "?"
    for step, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(n) >= step:
            scaled = n / step
            return f"{scaled:.0f}{suffix}" if abs(scaled) >= 10 else f"{scaled:.1f}{suffix}"
    return f"{n:.0f}" if float(n).is_integer() else f"{n:.1f}"


def gib(mib: float, *, unit: bool = True) -> str:
    """MiB -> compact GiB ('3888' -> '3.8G', '81920' -> '80G'). Sub-GiB stays in M; ``?`` for a number
    that is not finite."""
    if not finite(mib):
        return "?"
    if mib < 1024:
        return f"{mib:.0f}M" if unit else f"{mib:.0f}"
    g = mib / 1024
    s = f"{g:.1f}".rstrip("0").rstrip(".") if g < 10 else f"{g:.0f}"
    return f"{s}G" if unit else s


def mem_of(mib: float, total_mib: float) -> str:
    """'3.8/80G' — a memory figure is only meaningful next to the capacity it is competing for.

    The numerator is expressed in the denominator's unit; formatted on its own, a few idle MiB would
    print as '2/24G', which reads as 2 GiB in use.
    """
    if not total_mib or not finite(mib):
        return gib(mib)
    g = mib / 1024
    if g < 0.05:
        num = "0"
    elif g < 10:
        num = f"{g:.1f}".rstrip("0").rstrip(".")
    else:
        num = f"{g:.0f}"
    return f"{num}/{gib(total_mib)}"


def bytes_h(n: float) -> str:
    """Bytes -> the token ``df -h`` would have printed ('426G', '1.5T', '61G').

    The disk numbers reach the renderer as bytes (the model stores no formatted strings), so the
    ``df`` look has to be reconstructed: 1024-based, one decimal below 10, none above. A number that
    is not finite is ``?``.
    """
    if not finite(n):
        return "?"
    v, suffixes = float(n), ("", "K", "M", "G", "T")
    step = 0
    while v >= 1024 and step < len(suffixes) - 1:
        v /= 1024
        step += 1
    s = f"{v:.1f}".rstrip("0").rstrip(".") if v < 10 else f"{v:.0f}"
    return f"{s}{suffixes[step]}"


def ellipsize(text: str, width: int) -> str:
    """Trim to ``width`` cells, the ``…`` included, breaking on a word boundary in the second half so a
    one-line summary never ends mid-word. An escape sequence is kept whole, and a color still on
    where the text is cut is reset after the ``…``."""
    if display_width(text) <= width:
        return text
    room = max(0, width - 1)
    kept: list[tuple[str, bool]] = []
    for token, escape in _tokens(text):
        if not escape:
            if _char_width(token) > room:
                break
            room -= _char_width(token)
        kept.append((token, escape))
    cells, space = 0, None
    for i, (token, escape) in enumerate(kept):
        if not escape:
            if token == " " and cells > width // 2:
                space = i
            cells += _char_width(token)
    if space is not None:
        kept = kept[:space]
    while kept and not kept[-1][1] and kept[-1][0] == " ":
        kept.pop()
    escapes = [token for token, escape in kept if escape]
    reset = "\033[0m" if escapes and escapes[-1] not in _RESETS else ""
    return "".join(token for token, _ in kept) + "…" + reset
