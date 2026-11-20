"""The fleet as a static HTML page — one file, no JavaScript, no external request.

The renderer reads the same typed snapshot as the terminal view and emits ``<table>`` elements, with
each row's severity as a CSS class (``.sev-warn``).

Three properties this file is responsible for:

* **Nothing remote is ever trusted.** Job names, usernames, node names, a site tool's raw output —
  all of it comes off other people's machines and every one goes through ``escape()``. A job called
  ``<script>`` must render as text.
* **Self-contained.** No CDN, no font, no image, no script: the page is readable from a file:// URL
  and from a laptop with no network. ``<meta http-equiv="refresh">`` is what keeps it current, and
  it costs no JavaScript.
* **The same cells as the terminal.** The row builders come from ``render.terminal`` with color
  forced off — a cell cannot say one thing on screen and another in the browser, and a column added
  to one view appears in the other.
"""

from __future__ import annotations

import os
import socket
import tempfile
from datetime import datetime
from html import escape
from pathlib import Path

from ..model import OUT_OF_SERVICE, BudgetKind, FleetSnapshot, Kind, ServerSnapshot, Severity
from . import terminal, ui

#: Honored so a test (or a second fleet) can point the published files elsewhere.
DATA_ENV = "XDG_DATA_HOME"

#: How often the browser re-reads the file. Matches the snapshot timer's 15 min with room to spare:
#: a page that refreshes faster than the data behind it only burns battery.
REFRESH_S = 300

#: The node table's two unlabeled terminal columns, named for the browser (see terminal.NODE_HEADERS).
NODE_HEADERS = ["NODE", "STATE", "USE", "GPUS", "CPUS", "FREE", "USERS"]
#: The same for a box's card table (terminal.GPU_HEADERS).
GPU_HEADERS = ["GPU", "USE", "", "MEM", "FREE", "UTIL", ""]

#: Columns of the plain-text sibling: fixed, so the file reads the same whoever writes it and from
#: whichever terminal (the timer has none).
TEXT_WIDTH = 120

#: ``reused`` values: why a page shows the cache and not rows a pass has just read. ``CACHED`` is
#: ``hpc html --cached`` (nobody was asked); ``HELD`` is a run in which the probe gate held every
#: server, because all of them had been asked recently enough.
CACHED, HELD = "cached", "held"

#: A dark palette with one color per severity, given to a whole row. The terminal colors single cells
#: and maps a severity per table (a WARN node is red there, a WARN grant yellow); it has no blue, which
#: the page gives the INFO level.
CSS = """\
:root { color-scheme: dark; }
html { background: #14161a; }
body { background: #14161a; color: #d8dee9; margin: 0; padding: 1.5rem;
       font-family: "JetBrains Mono", "DejaVu Sans Mono", "Menlo", monospace;
       font-size: 13px; line-height: 1.45; }
.head { color: #7a8494; font-size: 12px; border-bottom: 1px solid #2a2f38;
        padding-bottom: .5rem; margin-bottom: 1rem; }
.head b { color: #b8c2d0; font-weight: 600; }
h2 { color: #b8c2d0; font-size: 13px; font-weight: 600; margin: 1.6rem 0 .35rem; }
h2 .meta { color: #7a8494; font-weight: 400; }
.wrap { overflow-x: auto; }
table { border-collapse: collapse; margin: 0 0 .3rem; }
th { color: #7a8494; font-weight: 400; text-align: left; white-space: nowrap;
     padding: 0 .9rem .25rem 0; border-bottom: 1px solid #2a2f38; }
td { padding: .05rem .9rem .05rem 0; white-space: pre; }
td.num, th.num { text-align: right; }
ul.alerts { list-style: none; margin: 0 0 1rem; padding: 0; }
p.foot, p.note { color: #7a8494; margin: .1rem 0 0; }
div.note { color: #7a8494; margin-bottom: 1rem; }
.stale { color: #e3b341; border: 1px solid #4a3f1a; background: #221d10;
         padding: .4rem .6rem; margin-bottom: 1rem; }
.sev-ok { color: #7ee787; }
.sev-info { color: #79c0ff; }
.sev-warn { color: #e3b341; }
.sev-crit { color: #ff7b72; }
.sev-unknown { color: #7a8494; }
"""


# --------------------------------------------------------------------------- paths
def data_dir() -> Path:
    """``$XDG_DATA_HOME/compute``, else ``~/.local/share/compute``."""
    root = os.environ.get(DATA_ENV)
    base = Path(root).expanduser() if root else Path.home() / ".local" / "share"
    return base / "compute"


def default_path() -> Path:
    return data_dir() / "status.html"


# --------------------------------------------------------------------------- building blocks
def sev_class(severity: Severity) -> str:
    return f"sev-{severity.value}"


def _cell(text: str, tag: str, right: bool) -> str:
    cls = ' class="num"' if right else ""
    return f"<{tag}{cls}>{escape(str(text))}</{tag}>"


def table(headers: list[str], rows: list[list[str]], severities: list[Severity] | None = None, align: str = "") -> str:
    """One HTML table. ``align`` is one char per column ('>' right-aligns), as in the terminal view.

    ``severities`` (one per row) becomes the row's CSS class — the whole row is tinted rather than a
    single cell, because in a browser the eye picks up a colored line far faster than a colored word.
    """
    align = (align + "<" * len(headers))[: len(headers)]
    head = "".join(_cell(h, "th", align[i] == ">") for i, h in enumerate(headers))
    out = [f'<div class="wrap"><table><thead><tr>{head}</tr></thead><tbody>']
    for i, row in enumerate(rows):
        cls = ""
        if severities is not None and i < len(severities):
            cls = f' class="{sev_class(severities[i])}"'
        cells = "".join(_cell(row[j] if j < len(row) else "", "td", align[j] == ">") for j in range(len(headers)))
        out.append(f"<tr{cls}>{cells}</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


# --------------------------------------------------------------------------- sections
def overview_table(snapshot: FleetSnapshot, now: datetime | None = None) -> str:
    """The fleet table, cell for cell the terminal overview's: how old a row is has its own column."""
    rows = [terminal.overview_row(s, now, bars=terminal.BAR_WIDTH) for s in snapshot.servers]
    return table(terminal.OVERVIEW_HEADERS, rows, [s.severity for s in snapshot.servers], align="<<>>>><<<")


def alerts_list(snapshot: FleetSnapshot, now: datetime | None = None) -> str:
    """Every alert, most serious first, behind the marker the terminal gives its severity."""
    alerts = terminal.sorted_alerts(snapshot, now)
    if not alerts:
        return '<p class="foot sev-ok">nothing needs attention</p>'
    items = "\n".join(
        f'<li class="{sev_class(a.severity)}">{terminal.alert_mark(a)[0]}  {escape(a.message)}</li>' for a in alerts
    )
    return f'<ul class="alerts">\n{items}\n</ul>'


def job_section(s: ServerSnapshot, now: datetime | None = None) -> str:
    """The per-server job block: the same table ``hpc -d`` prints, plus its summary line."""
    box = s.kind is Kind.BOX
    rows = terminal.box_job_rows(s) if box else terminal.slurm_job_rows(s)
    others = terminal.others_line(s) if box else ""
    if not rows and not others:
        return ""
    # A box's rows are the user's own processes, which are running by definition; a cluster's carry the
    # per-job severity the collector worked out (pending, blocked, ...).
    severities = [Severity.OK] * len(rows) if box else [j.severity for j in s.jobs]
    section = "gpus" if box else "jobs"
    out = [f'<h2>{escape(s.name)} <span class="meta">{section} · {escape(terminal.fresh_label(s, section, now))}</span></h2>']
    if rows:
        out.append(table(terminal.BOX_HEADERS if box else terminal.SLURM_HEADERS, rows, severities))
    if others:
        out.append(f'<p class="note">{escape(others)}</p>')
    summary = terminal.box_summary(s) if box else terminal.slurm_summary(s)
    if summary:
        out.append(f'<p class="foot">── {escape(summary)}</p>')
    return "\n".join(out)


def node_section(s: ServerSnapshot, now: datetime | None = None) -> str:
    if not s.nodes:
        return ""
    parts = ",".join(s.node_partitions or []) or "all partitions"
    free = s.capacity.gpus_free or 0
    total = s.capacity.gpus_total or 0
    return "\n".join(
        [
            f'<h2>{escape(s.name)} <span class="meta">nodes ({escape(parts)}) · '
            f"{escape(terminal.fresh_label(s, 'nodes', now))}</span></h2>",
            table(NODE_HEADERS, terminal.node_rows(s), [n.severity for n in s.nodes], align="<<<>><<"),
            f'<p class="foot">── {free} of {total} GPUs free across {len(s.nodes)} node(s)</p>',
        ]
    )


def gpu_section(s: ServerSnapshot, now: datetime | None = None) -> str:
    """A box's cards: the table ``hpc gpus`` and ``hpc -d`` print."""
    head = f'<h2>{escape(s.name)} <span class="meta">gpus · {escape(terminal.fresh_label(s, "gpus", now))}</span></h2>'
    if not s.gpus:
        note = "0 GPUs reported" if terminal.has_data(s, "gpus", now) else "GPU information unavailable"
        return f'{head}\n<p class="note">{note}</p>'
    return f"{head}\n" + table(GPU_HEADERS, terminal.gpu_rows(s), [card.severity for card in s.gpus], align="<<>>><<")


def budget_section(snapshot: FleetSnapshot, now: datetime | None = None) -> str:
    """Every grant, as ``hpc budget`` prints them: what is left, when it runs out at the rate of the
    last week, when it ends."""
    headers, rows = terminal.budget_table(snapshot, now=now)
    severities = []
    for s in snapshot.servers:
        severities += [b.severity if b.kind is not BudgetKind.NONE else Severity.UNKNOWN for b in s.budgets]
        if terminal.quota_sum(s) is not None:
            severities.append(Severity.UNKNOWN)  # the total row is a sum, not a grant with a state of its own
    return '<h2>budget <span class="meta">per grant</span></h2>\n' + table(headers, rows, severities)


def _reuse_note(snapshot: FleetSnapshot, now: datetime, *, stale: bool, reused: str | None) -> tuple[str, str]:
    """``(css class, sentence)`` saying that the rows are not from a pass that has just read them, or
    ``("", "")``. The age in it is the data's (``terminal.fleet_age``), never the time of this render."""
    age = terminal.fleet_age(snapshot, now)
    if stale:
        return "stale", (
            "every server was unreachable on the last run — showing the previous snapshot instead. "
            f"The data is {age}; the AGE column says how old each row is."
        )
    if reused == CACHED:
        return "stale", f"rendered from the cache (--cached): no server was asked. The data is {age}."
    if reused == HELD:
        return "note", f"no server was due for a probe on this run — rendered from the cache. The data is {age}."
    return "", ""


# --------------------------------------------------------------------------- the page
def _head(snapshot: FleetSnapshot, now: datetime, machine: str, publisher: str) -> str:
    """The first line of the page and of its text sibling: when, where and by what it was written, and
    how old the data in it is (``terminal.fleet_age``, from the rows' own ages)."""
    stamp = now.isoformat(timespec="seconds")
    return f"{stamp} · {machine} · published by {publisher} · data {terminal.fleet_age(snapshot, now)}"


def render(
    snapshot: FleetSnapshot,
    *,
    now: datetime | None = None,
    stale: bool = False,
    host: str | None = None,
    publisher: str = "hpc html",
    reused: str | None = None,
) -> str:
    """The whole page as one string. Pure: no clock beyond ``now``, no files, no network.

    ``publisher`` is the command that wrote the page and goes into its header. ``stale`` says no
    server answered and ``reused`` (``CACHED``, ``HELD``) that none was asked: either way the page
    says so and gives the age of the data, so a page written a second ago cannot pass for a reading
    taken a second ago.
    """
    clock = now or datetime.now()
    machine = host if host is not None else socket.gethostname()
    with ui.plain_color():
        stamp = clock.isoformat(timespec="seconds")
        rest = escape(_head(snapshot, clock, machine, publisher)).removeprefix(stamp)
        body = [f'<div class="head"><b>{stamp}</b>{rest}</div>']
        css_class, note = _reuse_note(snapshot, clock, stale=stale, reused=reused)
        if note:
            body.append(f'<div class="{css_class}">{escape(note)}</div>')
        body.append("<h2>HPC OVERVIEW</h2>")
        body.append(alerts_list(snapshot, clock))
        body.append(overview_table(snapshot, clock))
        counted, totals, caveat = terminal.job_totals(snapshot.servers, clock)
        summary = (
            f"{totals} across {len(counted)} server(s)" if counted else f"no job data from {len(snapshot.servers)} server(s)"
        )
        body.append(f'<p class="foot">── {escape(" · ".join(filter(None, [summary, caveat])))}</p>')
        for s in snapshot.servers:
            body.append(job_section(s, clock))
            if s.kind is Kind.BOX:
                body.append(gpu_section(s, clock))
            elif s.status not in OUT_OF_SERVICE:
                body.append(node_section(s, clock))
        body.append(budget_section(snapshot, clock))
    return "\n".join(
        [
            "<!DOCTYPE html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f'<meta http-equiv="refresh" content="{REFRESH_S}">',
            f"<title>HPC fleet — {escape(machine)}</title>",
            f"<style>\n{CSS}</style>",
            "</head>",
            "<body>",
            *[b for b in body if b],
            "</body>",
            "</html>",
            "",
        ]
    )


def render_text(
    snapshot: FleetSnapshot,
    *,
    now: datetime | None = None,
    stale: bool = False,
    host: str | None = None,
    publisher: str = "hpc html",
    reused: str | None = None,
) -> str:
    """The plain-text sibling: exactly what ``NO_COLOR=1 hpc -d`` prints, under the same header."""
    clock = now or datetime.now()
    machine = host if host is not None else socket.gethostname()
    with ui.plain_color():
        text = terminal.render_overview(snapshot, detail=True, now=clock, width=TEXT_WIDTH)
        _css_class, note = _reuse_note(snapshot, clock, stale=stale, reused=reused)
    rule = "-" * 74
    return f"{_head(snapshot, clock, machine, publisher)}\n{rule}\n" + (f"{note}\n" if note else "") + f"\n{text}\n"


def _write_atomic(path: Path, text: str) -> None:
    """Temp file in the same directory, then ``os.replace`` — a reader sees the old page or the new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o600)  # the page carries usernames and job names: keep it to this account
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write(
    snapshot: FleetSnapshot,
    path: Path | None = None,
    *,
    now: datetime | None = None,
    stale: bool = False,
    host: str | None = None,
    publisher: str = "hpc html",
    reused: str | None = None,
) -> tuple[Path, Path]:
    """Publish the page and its text sibling. Returns ``(html_path, txt_path)``."""
    target = Path(path) if path is not None else default_path()
    txt = target.with_suffix(".txt")
    if target.suffix.lower() == ".txt":
        raise ValueError(f"{target}: the page cannot end in .txt, the suffix of its text copy")
    _write_atomic(target, render(snapshot, now=now, stale=stale, host=host, publisher=publisher, reused=reused))
    _write_atomic(txt, render_text(snapshot, now=now, stale=stale, host=host, publisher=publisher, reused=reused))
    return target, txt
