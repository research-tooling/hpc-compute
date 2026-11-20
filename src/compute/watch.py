"""Interactive terminal view for ``hpc watch``, which shows the cached snapshot until fresh rows arrive.

Textual is imported only from this module, after the ordinary CLI has checked that watch is
running in a terminal. Widgets consume typed snapshots and the non-blocking controller; no UI
callback opens a connection itself. Every cell the terminal views also print is built by their
functions (``render.terminal``), text and color, so the dashboard cannot word or color it otherwise.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from typing import TYPE_CHECKING, Any, Hashable

from .model import Alert, BudgetKind, FleetSnapshot, Kind, ServerSnapshot, Severity
from .render import terminal, ui
from .render.ui import Cell, bytes_h, display_width, gib, human_h, mem_of, styled

if TYPE_CHECKING:
    from .watch_state import WatchController

MIN_WIDTH, MIN_HEIGHT = 80, 24
#: Automatic refresh stops after this long without a key: a dashboard left open overnight in a
#: terminal nobody is looking at should not keep logging in to every login node in the registry.
IDLE_PAUSE_S = 30 * 60.0
_monotonic = time.monotonic
#: The wall clock every age, totals line and RUNS OUT cell is computed against; tests replace it.
_now = datetime.now
_NO_DATA = ("?", "n/a")

#: One cell of a dashboard table: what it shows (a ``Cell`` keeps the terminal's colors), what a
#: change of is underlined, and a style over the whole cell.
_Row = list[tuple[Cell | str, Hashable, str]]


def _fleet_cells(
    server: ServerSnapshot, *, now: datetime, compact: bool = False, bars: int = 0
) -> dict[str, tuple[Cell, Hashable, str]]:
    """One server's fleet row, keyed like ``_FLEET_COLUMNS``: ``(cell, what a change of is underlined, style)``.

    The cells are the terminal overview's own (``terminal.overview_cells``), text and color, so the
    two views cannot word or color a number, an age or a budget differently. AGE moves with the
    clock and is never underlined; NEXT counts down between probes and is underlined only when its
    kind changes. ``bars`` is the width of the bar that leads FREE CAPACITY and REMAINING, as in the
    terminal.
    """
    _name, status, age, run, pend, nxt, capacity, budget, ends = terminal.overview_cells(
        server, now, compact=compact, bars=bars
    )
    jobs = run if run.text == pend.text and run.text in _NO_DATA else run + " / " + pend
    start_s, slot = terminal.next_start(server)
    return {
        "server": (styled(server.name.upper(), "bold"), (server.name, server.label), ""),
        "state": (status, status.text, ""),
        "age": (age, None, ""),
        "jobs": (jobs, jobs.text, ""),
        "next": (nxt, (start_s is None, slot), ""),
        "available": (capacity, capacity.text, ""),
        "budget": (budget, budget.text, ""),
        "ends": (ends, ends.text, ""),
    }


def _job_rows(server: ServerSnapshot) -> list[tuple[str, _Row]]:
    """The Jobs tab: a box's GPU processes, or a cluster's jobs with the terminal's STATE, TIME,
    STARTS and QUEUE cells (``hpc jobs``)."""
    rows = []
    if server.kind is Kind.BOX:
        for card in server.gpus:
            for proc in card.procs:
                rows.append(
                    (
                        f"proc:{card.index}:{proc.pid}",
                        [
                            (str(proc.pid), proc.pid, ""),
                            ("RUNNING", (proc.pid, "RUNNING"), "green"),
                            (proc.command or "—", proc.command, ""),
                            (terminal.dur_short(proc.elapsed_s), None, ""),
                            ("—", None, "dim"),
                            ("—", None, "dim"),
                            (
                                f"gpu{card.index} · {mem_of(proc.mem_mib or 0, card.mem_total_mib or 0)}",
                                (card.index, proc.mem_mib),
                                "dim",
                            ),
                            (proc.user or "?", proc.user, ""),
                        ],
                    )
                )
        return rows
    for job in server.jobs:
        rows.append(
            (
                f"job:{job.job_id}",
                [
                    (job.job_id, job.job_id, ""),
                    (terminal.job_state(job), (job.state, job.blocked, job.severity), ""),
                    (job.name or "—", job.name, ""),
                    (terminal.job_time(job), None, ""),
                    (terminal.job_starts(job), job.eta_kind, ""),
                    (terminal.job_queue(job), (job.queue_rank, job.queue_depth), ""),
                    (job.reason or "—", job.reason, ""),
                    (job.user or "?", job.user, ""),
                ],
            )
        )
    return rows


def _hardware_rows(server: ServerSnapshot) -> list[tuple[str, _Row]]:
    """The GPUs / nodes tab: a box's cards, or a cluster's nodes with the terminal's free cell."""
    rows = []
    if server.kind is Kind.BOX:
        for card in server.gpus:
            known = card.mem_total_mib is not None and card.mem_used_mib is not None
            used = mem_of(card.mem_used_mib, card.mem_total_mib) if known else "?"
            free = gib(max(0, card.mem_total_mib - card.mem_used_mib)) if known else "?"
            users = ", ".join(sorted({proc.user or "?" for proc in card.procs})) or "idle"
            rows.append(
                (
                    f"gpu:{card.index}",
                    [
                        (f"gpu{card.index}", card.index, "bold"),
                        ("active" if card.procs else "idle", tuple(proc.pid for proc in card.procs), ""),
                        (used, (card.mem_used_mib, card.mem_total_mib), ""),
                        (free, (card.mem_used_mib, card.mem_total_mib), ""),
                        (f"{card.util_pct}%" if card.util_pct is not None else "?", card.util_pct, ""),
                        (users, tuple((proc.pid, proc.user) for proc in card.procs), ""),
                    ],
                )
            )
        return rows
    for node in server.nodes:
        with ui.plain_color():  # the terminal's own cell: "3 free", "ALL FREE", "full"
            free = terminal.node_free(node)
        gpu = f"{node.gpus_used}/{node.gpus_total} {node.gpu_type}".rstrip() if node.gpus_total > 0 else "?"
        cpu = f"{node.cpus_used}/{node.cpus_total} CPU" if node.cpus_total > 0 else "?"
        rows.append(
            (
                f"node:{node.node}",
                [
                    (node.node, node.node, "bold"),
                    (node.state or "?", (node.state, node.severity), ""),
                    (gpu, (node.gpus_used, node.gpus_total, node.gpu_type), ""),
                    (cpu, (node.cpus_used, node.cpus_total), ""),
                    (free, (node.gpus_used, node.gpus_total, node.severity), ""),
                    (", ".join(node.users) or "—", tuple(node.users), ""),
                ],
            )
        )
    return rows


def _budget_rows(server: ServerSnapshot, now: datetime) -> list[tuple[str, _Row]]:
    """The Budget tab: every grant of ``server``, with the terminal's remaining amount and share,
    RUNS OUT and ENDS cells, and a total where ``hpc budget`` has one."""
    rows = []
    today = now.date()
    for index, budget in enumerate(server.budgets):
        remaining, percent = "?", "?"
        limit = human_h(budget.limit) if budget.limit is not None else "?"
        unit_type = budget.unit or budget.kind.value
        if budget.kind is BudgetKind.QUOTA and budget.used is not None and budget.limit is not None:
            remaining = terminal.amount_left(budget.spent, budget.limit)
            percent = terminal.percent_left(budget.spent, budget.limit) or "—"
        elif budget.kind is BudgetKind.POOLED:
            remaining, limit, percent = f"{budget.pool} pool", "—", "—"
        elif budget.kind is BudgetKind.FAIRSHARE:
            factor = terminal.factor_text(budget.fairshare) if budget.fairshare is not None else "?"
            remaining, limit, unit_type = f"factor {factor}", "not a quota", "fairshare"
        elif budget.kind is BudgetKind.DISK:
            remaining = f"{bytes_h(budget.free)} free" if budget.free is not None else "?"
            limit = bytes_h(budget.limit) if budget.limit is not None else "?"
            percent = (terminal.percent_left(budget.frac, 1.0) or "—") if budget.frac is not None else "?"
            unit_type = "disk"
        elif budget.kind is BudgetKind.RAW:
            remaining, limit = budget.raw or "?", "raw"
        elif budget.kind is BudgetKind.ERROR:
            remaining, limit = "error", "?"
        elif budget.kind is BudgetKind.NONE:
            remaining, limit = "not configured", "—"
        runs_out = terminal.budget_runs_out(budget, today)  # with the rate: this table scrolls sideways
        note = budget.note or (f"state: {budget.grant_state}" if budget.grant_state else "—")
        if budget.kind is BudgetKind.POOLED and budget.used is not None:
            note = f"{human_h(budget.used)} {budget.unit or ''} used here".replace("  ", " ")
        default_mark = terminal.default_grant_mark(budget, server)  # the terminal's " ●" on the default account
        semantic = (
            budget.kind,
            budget.grant,
            budget.account,
            budget.used,
            budget.pool_used,
            budget.limit,
            budget.free,
            budget.frac,
            budget.fairshare,
            budget.ends,
            budget.grant_state,
            budget.raw,
            budget.note,
        )
        rows.append(
            (
                f"budget:{index}:{budget.grant or ''}:{budget.account or ''}",
                [
                    ((budget.grant or "—") + default_mark, (budget.grant, default_mark), ""),
                    (budget.account or "—", budget.account, ""),
                    (remaining, semantic, ""),
                    (limit, budget.limit, ""),
                    (percent, (budget.frac, budget.used, budget.limit), ""),
                    (unit_type, (budget.unit, budget.kind), ""),
                    (runs_out if runs_out.text else "—", budget.runs_out, ""),
                    (terminal.budget_ends(budget), (budget.ends, budget.grant_state), ""),
                    (note, budget.note, ""),
                ],
            )
        )
    total = terminal.quota_sum(server)
    if total is not None:
        used, limit, unit = total
        rows.append(
            (
                f"budget:total:{unit or ''}",
                [
                    ("Σ active grants", total, "bold"),
                    ("across accounts", total, "bold"),
                    (terminal.amount_left(used, limit), total, "bold"),
                    (human_h(limit), total, "bold"),
                    (terminal.percent_left(used, limit) or "—", total, "bold"),
                    (unit or "?", unit, "bold"),
                    ("—", None, "bold"),
                    ("—", None, "bold"),
                    ("capacity in separate grant pools", total, "dim"),
                ],
            )
        )
    return rows


def _alerts(snapshot: FleetSnapshot, errors: dict[str, str], *, now: datetime) -> list[Alert]:
    """The fleet's alerts in the terminal's order (CRIT, WARN, INFO), each once.

    Two kinds of line exist only here: a server that does not answer and whose row has no
    ``unreachable`` alert yet (a row read from an older cache), and what the controller reports about
    a probe or a cache write that raised — left out when a row's own alert already quotes it.
    """
    extra = [
        Alert("unreachable", Severity.WARN, f"{server.name}: unreachable — {server.error}")
        for server in snapshot.servers
        if not server.reachable and server.error and not any(alert.code == "unreachable" for alert in server.alerts)
    ]
    listed = terminal.sorted_alerts(snapshot, now, extra)
    for name, message in errors.items():
        if not any(message in alert.message for alert in listed):
            extra.append(Alert("probe_error", Severity.WARN, f"{name}: {message}"))
    unique: dict[str, Alert] = {}
    for alert in terminal.sorted_alerts(snapshot, now, extra):
        unique.setdefault(alert.message, alert)
    return list(unique.values())


def run_watch(configs: list[Any], *, interval: float, previous: FleetSnapshot | None = None) -> int:
    """Run the TUI, then gather bounded shutdown diagnostics after terminal restoration."""
    from .watch_state import WatchController

    controller = WatchController(configs, interval=interval, previous=previous)
    app = HPCWatchApp(controller)
    errors: tuple[str, ...] = ()
    try:
        app.run()
    finally:
        errors = controller.finish_stop(timeout=1.5)
        for error in errors:
            print(f"hpc watch: {error}", file=sys.stderr)
    return 1 if errors else 0


# Textual is imported only here, so a command other than watch never loads it.
from rich.text import Text  # noqa: E402
from textual import events  # noqa: E402
from textual.app import App, ComposeResult  # noqa: E402
from textual.binding import Binding  # noqa: E402
from textual.containers import Vertical, VerticalScroll  # noqa: E402
from textual.coordinate import Coordinate  # noqa: E402
from textual.theme import Theme  # noqa: E402
from textual.widgets import DataTable, Static, TabbedContent, TabPane  # noqa: E402

#: The terminal overview's columns, with RUN and PEND in one. NEXT and ENDS are left out where the
#: table does not fit otherwise, and ENDS whenever no grant has an end date, as in the terminal.
_FLEET_COLUMNS = (
    ("server", "SERVER"),
    ("state", "STATUS"),
    ("age", "AGE"),
    ("jobs", "RUN / PEND"),
    ("next", "NEXT"),
    ("available", "FREE CAPACITY"),
    ("budget", "REMAINING"),
    ("ends", "ENDS"),
)
#: Rows the alert region shows before it scrolls.
_ALERT_ROWS = 6
_JOB_COLUMNS = (
    ("id", "JOB / PID"),
    ("state", "STATE"),
    ("name", "FULL NAME / COMMAND"),
    ("elapsed", "ELAPSED"),
    ("start", "STARTS"),
    ("queue", "QUEUE"),
    ("reason", "QUEUE REASON"),
    ("user", "USER"),
)
_HARDWARE_COLUMNS = (
    ("resource", "GPU / NODE"),
    ("state", "STATE"),
    ("memory", "MEMORY / GPU ALLOC"),
    ("free", "FREE / CPU ALLOC"),
    ("util", "UTIL / FREE"),
    ("users", "USERS"),
)
_BUDGET_COLUMNS = (
    ("grant", "GRANT"),
    ("account", "ACCOUNT"),
    ("remaining", "REMAINING"),
    ("limit", "LIMIT"),
    ("percent", "% LEFT"),
    ("unit", "UNIT / TYPE"),
    ("runs_out", "RUNS OUT"),
    ("expiry", "EXPIRY"),
    ("note", "NOTE"),
)

_TERMINAL_THEME = Theme(
    name="hpc-watch-ansi",
    ansi=True,
    primary="ansi_blue",
    secondary="ansi_cyan",
    warning="ansi_yellow",
    error="ansi_red",
    success="ansi_green",
    accent="ansi_magenta",
    foreground="ansi_default",
    background="ansi_default",
    surface="ansi_default",
    panel="ansi_default",
    boost="ansi_default",
    dark=False,
    variables={
        "ansi-background": "ansi_default",
        "ansi-foreground": "ansi_default",
        "border": "ansi_blue",
        "border-blurred": "ansi_default",
        "scrollbar": "ansi_blue",
        "scrollbar-hover": "ansi_cyan",
        "scrollbar-active": "ansi_cyan",
        "scrollbar-background": "ansi_default",
        "scrollbar-corner-color": "ansi_default",
    },
)


def _text(value: Cell | str, style: str = "") -> Text:
    """Make a literal cell: Rich markup in remote strings is never parsed. A ``Cell`` keeps the
    colors of its runs; ``style`` applies on top, to the whole cell."""
    if not isinstance(value, Cell):
        return Text(value, style=style, no_wrap=True, overflow="ellipsis")
    text = Text(no_wrap=True, overflow="ellipsis")
    for run, styles in value.runs:
        text.append(run, " ".join(styles))
    if style:
        text.stylize(style)
    return text


class HPCWatchApp(App[None]):
    """Keyboard-first fleet dashboard with stable keyed tables."""

    CSS = """
    Screen { layout: vertical; background: ansi_default; color: ansi_default; }
    #header { height: 1; padding: 0 1; background: ansi_default; color: ansi_default; text-style: bold; }
    #alerts-box { height: auto; max-height: 6; padding: 0 1; background: ansi_default; scrollbar-size-vertical: 1; }
    #alerts { height: auto; background: ansi_default; }
    #fleet { height: 11; border: round ansi_blue; background: ansi_default; }
    #detail { height: 1fr; min-height: 8; border: round ansi_blue; background: ansi_default; }
    TabPane { padding: 0; }
    Tab { background: ansi_default; color: ansi_default; text-opacity: 100%; }
    Tab.-active { color: ansi_blue; text-style: underline; }
    Underline { background: ansi_default; color: ansi_blue; }
    .pane-body { height: 1fr; }
    .detail-heading { height: 1; padding: 0 1; text-style: bold; color: ansi_default; }
    .section-note { height: 1; padding: 0 1; color: ansi_default; }
    .detail-table { height: 1fr; }
    DataTable { background: ansi_default; color: ansi_default; scrollbar-color: ansi_blue;
        scrollbar-color-hover: ansi_cyan; scrollbar-background: ansi_default; }
    DataTable > .datatable--header { background: ansi_default; color: ansi_default; text-style: bold underline; }
    DataTable > .datatable--odd-row, DataTable > .datatable--even-row { background: ansi_default; }
    DataTable > .datatable--cursor { background: ansi_default; color: ansi_default; text-style: reverse; }
    DataTable > .datatable--hover { background: ansi_default; color: ansi_default; text-style: underline; }
    #key-hints { height: 1; padding: 0 1; background: ansi_default; color: ansi_default; }
    #resize { display: none; layer: overlay; width: 100%; height: 100%; background: ansi_default;
        color: ansi_default; content-align: center middle; text-style: bold; }
    """
    BINDINGS = [
        Binding("tab", "cycle_pane", "pane", show=False, priority=True),
        Binding("1", "show_jobs", "jobs", show=False, priority=True),
        Binding("2", "show_hardware", "GPUs/nodes", show=False, priority=True),
        Binding("3", "show_budget", "budget", show=False, priority=True),
        Binding("r", "refresh_now", "refresh", show=False, priority=True),
        Binding("space", "toggle_pause", "pause", show=False, priority=True),
        Binding("q", "quit", "quit", show=False, priority=True),
        Binding("ctrl+c", "quit", "quit", show=False, priority=True),
    ]

    def __init__(self, controller: WatchController) -> None:
        # Textual consumes NO_COLOR during setup; restore the caller's environment while preserving
        # the resulting monochrome filter on this app instance.
        no_color = os.environ.get("NO_COLOR")
        try:
            super().__init__(ansi_color=True)
        finally:
            if no_color is not None:
                os.environ["NO_COLOR"] = no_color
        self.register_theme(_TERMINAL_THEME)
        self.theme = _TERMINAL_THEME.name
        self.controller = controller
        self.selected_name: str | None = None
        self._last_semantic: dict[tuple[str, str, str], Hashable] = {}
        self._highlight_until: dict[tuple[str, str, str], float] = {}
        self._display_cache: dict[tuple[str, str, str], tuple[str, str]] = {}
        self._columns_ready = False
        self._last_key = _monotonic()
        self._idle_paused = False  # paused by the idle timer, as opposed to by the space key
        self._woke = False  # the key being handled is the one that ended an idle pause

    def compose(self) -> ComposeResult:
        yield Static(id="header", markup=False)
        with VerticalScroll(id="alerts-box"):  # every alert in full, one per line; scrolls past _ALERT_ROWS
            yield Static(id="alerts", markup=False)
        yield DataTable(id="fleet", cursor_type="row", zebra_stripes=True, cell_padding=1)
        with TabbedContent(id="detail", initial="jobs-pane"):
            with TabPane("Jobs", id="jobs-pane"):
                with Vertical(classes="pane-body"):
                    yield Static(id="jobs-heading", classes="detail-heading", markup=False)
                    yield Static(id="jobs-note", classes="section-note", markup=False)
                    yield DataTable(id="jobs-table", classes="detail-table", cursor_type="row", cell_padding=1)
            with TabPane("GPUs / nodes", id="hardware-pane"):
                with Vertical(classes="pane-body"):
                    yield Static(id="hardware-heading", classes="detail-heading", markup=False)
                    yield Static(id="hardware-note", classes="section-note", markup=False)
                    yield DataTable(id="hardware-table", classes="detail-table", cursor_type="row", cell_padding=1)
            with TabPane("Budget", id="budget-pane"):
                with Vertical(classes="pane-body"):
                    yield Static(id="budget-heading", classes="detail-heading", markup=False)
                    yield Static(id="budget-note", classes="section-note", markup=False)
                    yield DataTable(id="budget-table", classes="detail-table", cursor_type="row", cell_padding=1)
        yield Static(
            "↑↓ select · Tab pane · 1–3 tabs · r refresh · Space pause · q quit",
            id="key-hints",
            markup=False,
        )
        yield Static("Terminal is too small — resize to at least 80×24.", id="resize", markup=False)

    def on_mount(self) -> None:
        self._add_columns(self.query_one("#jobs-table", DataTable), _JOB_COLUMNS)
        self._add_columns(self.query_one("#hardware-table", DataTable), _HARDWARE_COLUMNS)
        self._add_columns(self.query_one("#budget-table", DataTable), _BUDGET_COLUMNS)
        self._columns_ready = True
        self.query_one("#fleet", DataTable).focus()
        self.set_interval(0.15, self._tick)
        self._render()

    @staticmethod
    def _add_columns(table: DataTable, columns: tuple[tuple[str, str], ...]) -> None:
        for key, label in columns:
            table.add_column(_text(label), key=key, width=display_width(label))

    def on_resize(self, _event: events.Resize) -> None:
        if self.is_mounted and self._columns_ready:
            self._render()

    async def on_event(self, event: events.Event) -> None:
        # The one place every key passes through, before the priority bindings and the focused table
        # consume it — so "any key" really is any key, including the ones with no binding.
        if isinstance(event, events.Key):
            self._last_key = _monotonic()
            self._woke = self._idle_paused
            if self._idle_paused:
                self._idle_paused = False
                if self.controller.paused:
                    self.controller.toggle_pause()
                if self._columns_ready:
                    self._render()  # the header says "paused" until the next tick otherwise
        await super().on_event(event)

    def _tick(self) -> None:
        if not self._columns_ready or not list(self.query("#resize")):
            return
        if not self.controller.paused and _monotonic() - self._last_key >= IDLE_PAUSE_S:
            self._idle_paused = True
            self.controller.toggle_pause()
        self.controller.tick()
        self._render()

    def _servers(self) -> list[ServerSnapshot]:
        return self.controller.snapshot.servers

    def _selected(self) -> ServerSnapshot | None:
        servers = self._servers()
        if self.selected_name not in {server.name for server in servers}:
            self.selected_name = servers[0].name if servers else None
        return next((server for server in servers if server.name == self.selected_name), None)

    def _render(self) -> None:
        small = self.size.width < MIN_WIDTH or self.size.height < MIN_HEIGHT
        self.query_one("#resize", Static).display = small
        self.query_one("#header", Static).update(_text(self._header()))
        self.query_one("#alerts", Static).update(self._alert_text())
        if small:
            return
        self._selected()
        self._sync_fleet()
        self._sync_detail()
        self._size_fleet()

    def _size_fleet(self) -> None:
        table = self.query_one("#fleet", DataTable)
        height = max(4, min(11, len(self._servers()) + 3))
        table.styles.height = height
        # The header, the fleet table, a detail pane of 12 rows and the key hints come first; two rows
        # are always there, and the region scrolls.
        self.query_one("#alerts-box", VerticalScroll).styles.max_height = max(
            2, min(_ALERT_ROWS, self.size.height - height - 14)
        )
        self._fit_columns(table, minimum=1)

    def _sync_fleet(self) -> None:
        now = _now()
        table = self.query_one("#fleet", DataTable)
        # Four steps, the first that fits and not one chosen by a fixed width: the full cells with bars,
        # the shorter cells with bars, the shorter cells without, and those without NEXT and ENDS.
        tiers = (
            (False, terminal.BAR_WIDTH, set()),
            (True, terminal.BAR_WIDTH, set()),
            (True, 0, set()),
            (True, 0, {"next", "ends"}),
        )
        for compact, bars, hidden in tiers:
            cells = {server.name: _fleet_cells(server, now=now, compact=compact, bars=bars) for server in self._servers()}
            if all(row["ends"][0].text == "-" for row in cells.values()):
                hidden = hidden | {"ends"}
            columns = tuple(column for column in _FLEET_COLUMNS if column[0] not in hidden)
            widths = [
                max([display_width(label), *(display_width(row[key][0].text) for row in cells.values())])
                for key, label in columns
            ]
            if sum(widths) + 2 * table.cell_padding * len(columns) <= self.size.width - 2:
                break
        if [key.value for key in table.columns] != [key for key, _ in columns]:
            # A column came or went: build the table again. What was last shown is forgotten so every
            # cell is drawn; what each cell last meant is kept, so nothing is underlined for it.
            table.clear(columns=True)
            self._add_columns(table, columns)
            for cache_key in [key for key in self._display_cache if key[0] == "fleet"]:
                self._display_cache.pop(cache_key, None)
        rows = [(name, [row[key] for key, _ in columns]) for name, row in cells.items()]
        self._sync_table(table, columns, rows)
        if self.selected_name is not None:
            try:
                table.move_cursor(row=table.get_row_index(self.selected_name), scroll=False)
            except Exception:
                pass

    def _sync_detail(self) -> None:
        server = self._selected()
        if server is None:
            for prefix in ("jobs", "hardware", "budget"):
                self.query_one(f"#{prefix}-heading", Static).update(_text("No servers are configured."))
                self.query_one(f"#{prefix}-note", Static).update(_text("No data."))
            self._sync_table(self.query_one("#jobs-table", DataTable), _JOB_COLUMNS, [])
            self._sync_table(self.query_one("#hardware-table", DataTable), _HARDWARE_COLUMNS, [])
            self._sync_table(self.query_one("#budget-table", DataTable), _BUDGET_COLUMNS, [])
            return
        heading = (
            f"{server.name.upper()} — {server.label or ('GPU processes' if server.kind is Kind.BOX else 'cluster detail')}"
        )
        for prefix in ("jobs", "hardware", "budget"):
            self.query_one(f"#{prefix}-heading", Static).update(_text(heading))
        job_section = "gpus" if server.kind is Kind.BOX else "jobs"
        hardware_section = "gpus" if server.kind is Kind.BOX else "nodes"
        self._configure_detail_headers(server)
        self._set_note("jobs", job_section, server)
        self._set_note("hardware", hardware_section, server)
        self._set_note("budget", "budget", server)
        self._sync_table(self.query_one("#jobs-table", DataTable), _JOB_COLUMNS, _job_rows(server))
        self._sync_table(self.query_one("#hardware-table", DataTable), _HARDWARE_COLUMNS, _hardware_rows(server))
        self._sync_table(self.query_one("#budget-table", DataTable), _BUDGET_COLUMNS, _budget_rows(server, _now()))
        self._size_detail_columns()

    def _configure_detail_headers(self, server: ServerSnapshot) -> None:
        job_labels = (
            ["PID", "STATE", "COMMAND", "ELAPSED", "", "", "GPU / MEMORY", "USER"]
            if server.kind is Kind.BOX
            else [label for _, label in _JOB_COLUMNS]
        )
        hardware_labels = (
            ["GPU", "STATE", "MEMORY USED", "MEMORY FREE", "UTIL", "USERS"]
            if server.kind is Kind.BOX
            else ["NODE", "STATE", "GPU ALLOC", "CPU ALLOC", "FREE", "USERS"]
        )
        for table, columns, labels in (
            (self.query_one("#jobs-table", DataTable), _JOB_COLUMNS, job_labels),
            (self.query_one("#hardware-table", DataTable), _HARDWARE_COLUMNS, hardware_labels),
        ):
            for (key, _), label in zip(columns, labels, strict=True):
                column_key = next(column_key for column_key in table.columns if column_key.value == key)
                table.columns[column_key].label = _text(label)
            table.refresh(layout=True)

    def _size_detail_columns(self) -> None:
        for table in self.query(".detail-table"):
            assert isinstance(table, DataTable)
            self._fit_columns(table)

    @staticmethod
    def _fit_columns(table: DataTable, *, minimum: int = 8) -> None:
        """Give every column the width of its widest cell (a STATE column at least ``minimum``)."""
        for column_key, column in table.columns.items():
            content_width = display_width(column.label.plain)
            column_index = table.get_column_index(column_key)
            for row_index in range(table.row_count):
                value = table.get_cell_at(Coordinate(row_index, column_index))
                content_width = max(content_width, display_width(value.plain if isinstance(value, Text) else str(value)))
            column.width = max(minimum if column_key.value == "state" else 1, content_width)
            column.content_width = column.width
        table.refresh(layout=True)

    def _set_note(self, prefix: str, section: str, server: ServerSnapshot) -> None:
        self.query_one(f"#{prefix}-note", Static).update(_text(f"{section} · {terminal.fresh_label(server, section, _now())}"))

    def _sync_table(self, table: DataTable, columns: tuple[tuple[str, str], ...], rows: list[tuple[str, _Row]]) -> None:
        selected_key: str | None = None
        selected_index: int | None = None
        if table.row_count and table.is_valid_row_index(table.cursor_row):
            selected_key = table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value
            selected_index = table.cursor_row
        old_scroll_x, old_scroll_y = table.scroll_x, table.scroll_y
        desired = {row_key for row_key, _ in rows}
        for existing in list(table.rows):
            if existing.value not in desired:
                table.remove_row(existing)
                prefix = (table.id or "", existing.value)
                for cache_key in [key for key in self._display_cache if key[:2] == prefix]:
                    self._display_cache.pop(cache_key, None)
                    self._last_semantic.pop(cache_key, None)
                    self._highlight_until.pop(cache_key, None)
        existing_values = {row_key.value for row_key in table.rows}
        for row_key, cells in rows:
            if row_key not in existing_values:
                table.add_row(*[_text(display, style) for display, _, style in cells], key=row_key)
                existing_values.add(row_key)
            for (column_key, _), (display, semantic, base_style) in zip(columns, cells, strict=True):
                cache_key = (table.id or "", row_key, column_key)
                prior = self._last_semantic.get(cache_key, semantic)
                if cache_key in self._last_semantic and prior != semantic:
                    self._highlight_until[cache_key] = _monotonic() + 2.0
                self._last_semantic[cache_key] = semantic
                highlighted = self._highlight_until.get(cache_key, 0) > _monotonic()
                style = (
                    f"{base_style} underline".strip()
                    if base_style and highlighted
                    else "bold underline"
                    if highlighted
                    else base_style
                )
                rendered = (display, style)
                if self._display_cache.get(cache_key) != rendered:
                    table.update_cell(row_key, column_key, _text(display, style))
                    self._display_cache[cache_key] = rendered
        if selected_key in desired:
            new_index = table.get_row_index(selected_key)
            table.move_cursor(row=new_index, scroll=False)
            if selected_index is not None:
                old_scroll_y = max(0, old_scroll_y + new_index - selected_index)
        table.scroll_to(x=old_scroll_x, y=old_scroll_y, animate=False, force=True)

    def _header(self) -> str:
        if self.controller.paused and self._idle_paused:
            state = f"paused after {int(IDLE_PAUSE_S // 60)} min without a key · any key resumes"
        elif self.controller.paused:
            state = "paused"
        elif self.controller.refreshing:
            state = "refreshing"
        elif self.controller.next_due is None:
            state = "waiting"
        else:
            state = f"next refresh in {max(0, int(self.controller.next_due - _monotonic()))}s"
        in_flight = f" · probing {', '.join(self.controller.in_flight)}" if self.controller.in_flight else ""
        # The terminal's totals line: every row with counts is counted, with the age of the oldest.
        counted, totals, caveat = terminal.job_totals(self._servers(), _now())
        totals = " · ".join(filter(None, [totals if counted else "no job data", caveat]))
        return f"HPC WATCH · {state}{in_flight} · {totals}"

    def _alert_text(self) -> Text:
        """One line per alert, most serious first, with the terminal's marker and color. Lines wrap
        and the region scrolls, so nothing is cut."""
        alerts = _alerts(self.controller.snapshot, self.controller.last_error, now=_now())
        text = Text(no_wrap=False)
        for alert in alerts:
            mark, style = terminal.alert_mark(alert)
            text.append(("\n" if text else "") + f"{mark} {alert.message}", style=style)
        return text if alerts else Text("no alerts", style="dim")

    def on_data_table_row_highlighted(self, message: DataTable.RowHighlighted) -> None:
        table = message.data_table
        # A highlight posted while the fleet table was being rebuilt names its first row; by the time
        # it arrives the cursor is back on the selected server, and the message is out of date.
        current = message.cursor_row == table.cursor_row
        if table.id == "fleet" and current and message.row_key.value != self.selected_name:
            self.selected_name = message.row_key.value
            self._sync_detail()

    def action_cycle_pane(self) -> None:
        fleet = self.query_one("#fleet", DataTable)
        detail = self._active_detail_table()
        (detail if fleet.has_focus else fleet).focus()

    def _active_detail_table(self) -> DataTable:
        active = self.query_one("#detail", TabbedContent).active
        target = {"jobs-pane": "#jobs-table", "hardware-pane": "#hardware-table", "budget-pane": "#budget-table"}.get(
            active, "#jobs-table"
        )
        return self.query_one(target, DataTable)

    def _show_tab(self, pane: str) -> None:
        focused_detail = self._active_detail_table().has_focus
        self.query_one("#detail", TabbedContent).active = pane
        if focused_detail:
            self.call_after_refresh(self._active_detail_table().focus)

    def action_show_jobs(self) -> None:
        self._show_tab("jobs-pane")

    def action_show_hardware(self) -> None:
        self._show_tab("hardware-pane")

    def action_show_budget(self) -> None:
        self._show_tab("budget-pane")

    def action_refresh_now(self) -> None:
        self.controller.refresh()
        self._render()

    def action_toggle_pause(self) -> None:
        if not self._woke:  # the space that ended an idle pause has done its job; it does not pause again
            self.controller.toggle_pause()
        self._render()

    def action_quit(self) -> None:
        self.controller.stop()
        self.exit()

    def on_unmount(self) -> None:
        self._columns_ready = False
        self.controller.stop()
