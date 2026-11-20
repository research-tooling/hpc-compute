"""Headless Pilot coverage for the watch dashboard."""

from __future__ import annotations

import asyncio
import os
import re
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
from rich.text import Text
from textual.widgets import DataTable, Static, TabbedContent

from compute.model import (
    Alert,
    Budget,
    BudgetKind,
    Capacity,
    EtaKind,
    FleetSnapshot,
    Freshness,
    GpuCard,
    GpuProc,
    Kind,
    NodeRow,
    SectionStatus,
    ServerSnapshot,
    Severity,
    SlurmJob,
    freshness,
)
from compute.render import terminal, ui
from compute.watch import _TERMINAL_THEME, HPCWatchApp, _budget_rows, _fleet_cells, _job_rows

NOW = datetime.now()


@pytest.fixture(autouse=True)
def pinned_clock(monkeypatch):
    """The dashboard's wall clock stands at ``NOW``, so an age does not depend on when a test runs."""
    monkeypatch.setattr("compute.watch._now", lambda: NOW)


async def _settle(pilot, condition: Callable[[], bool], *, timeout: float = 5.0) -> None:
    """Let the app handle events until ``condition()`` holds or ``timeout`` seconds have passed. The
    caller asserts the condition afterward, so a timeout fails with that assertion's message."""
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        await pilot.pause(0.02)


class FakeController:
    def __init__(self, snapshot: FleetSnapshot) -> None:
        self.snapshot = snapshot
        self.paused = False
        self.in_flight: tuple[str, ...] = ()
        self.next_due: float | None = None
        self.last_error: dict[str, str] = {}
        self.refreshing = False
        self.refresh_calls = 0
        self.stopped = False

    def tick(self) -> list[ServerSnapshot]:
        return []

    def refresh(self) -> None:
        self.refresh_calls += 1
        self.refreshing = True

    def toggle_pause(self) -> bool:
        self.paused = not self.paused
        return self.paused

    def stop(self) -> None:
        self.stopped = True


def _status(*, age_s: int = 0, error: str | None = None) -> SectionStatus:
    return SectionStatus(last_attempt_at=NOW, last_success_at=NOW - timedelta(seconds=age_s), error=error)


def _slurm(name: str, *, jobs: int = 2) -> ServerSnapshot:
    rows = [
        SlurmJob(
            job_id=f"{name}-{index}",
            state="PENDING" if index % 2 else "RUNNING",
            user="user1",
            name=f"full training name {index}",
            reason="Resources [literal]" if index % 2 else "",
            elapsed_s=index * 70,
            eta_kind=EtaKind.ESTIMATE if index % 4 == 1 else EtaKind.SLOT if index % 4 == 3 else EtaKind.NONE,
            eta_s=3600 + index,
            queue_rank=index + 1,
            queue_depth=50,
        )
        for index in range(jobs)
    ]
    return ServerSnapshot(
        name=name,
        kind=Kind.SLURM,
        reachable=True,
        probed_at=NOW,
        node_partitions=["gpu"],
        capacity=Capacity(gpus_total=8, gpus_free=3, jobs_running=1, jobs_pending=max(0, jobs - 1)),
        jobs=rows,
        nodes=[NodeRow(node=f"{name}-n1", partition="gpu", state="mixed", gpus_total=8, gpus_used=5)],
        budgets=[Budget(kind=BudgetKind.QUOTA, grant="main", account="acct", used=25, limit=100, unit="node-h")],
        section_status={"jobs": _status(), "nodes": _status(), "budget": _status()},
    )


def _box(name: str) -> ServerSnapshot:
    return ServerSnapshot(
        name=name,
        kind=Kind.BOX,
        reachable=True,
        probed_at=NOW,
        gpus=[
            GpuCard(
                index=0,
                name="A100 [not markup]",
                mem_used_mib=1024,
                mem_total_mib=40960,
                util_pct=7,
                procs=[GpuProc(pid=7, user="ada", mem_mib=1024, command="python [bold]train[/]", gpu_index=0)],
            )
        ],
        budgets=[Budget(kind=BudgetKind.DISK, grant="home", used=20, limit=100, free=80, frac=0.2)],
        section_status={"gpus": _status(), "budget": _status()},
    )


def _fleet(*, many_jobs: bool = False) -> FleetSnapshot:
    names = ["vale", "meluxina", "deucalion", "discoverer", "vega", "altiplano", "musica-vie", "musica-inn", "musica-lnz"]
    servers = [_slurm(name, jobs=30 if many_jobs and name == "vale" else 2) for name in names]
    servers.extend([_box("elm"), _box("oak")])
    return FleetSnapshot(generated_at=NOW, servers=servers)


def _plain(cell: object) -> str:
    return cell.plain if isinstance(cell, Text) else str(cell)


def test_focus_navigation_tabs_and_resize() -> None:
    asyncio.run(_focus_navigation_tabs_and_resize())


async def _focus_navigation_tabs_and_resize() -> None:
    controller = FakeController(_fleet())
    app = HPCWatchApp(controller)  # type: ignore[arg-type]
    async with app.run_test(size=(120, 40)) as pilot:
        fleet = app.query_one("#fleet", DataTable)
        assert fleet.row_count == 11
        assert fleet.region.height == 11
        assert fleet.has_focus
        await pilot.click("#fleet", offset=(5, 4))
        await _settle(pilot, lambda: app.selected_name == "deucalion")
        assert app.selected_name == "deucalion"
        await pilot.press("up")
        await _settle(pilot, lambda: app.selected_name == "meluxina")
        assert app.selected_name == "meluxina"
        await pilot.press("tab")
        jobs = app.query_one("#jobs-table", DataTable)
        await _settle(pilot, lambda: jobs.has_focus)
        assert jobs.has_focus
        await pilot.press("down")
        await _settle(pilot, lambda: jobs.cursor_row == 1)
        assert jobs.cursor_row == 1
        assert app.selected_name == "meluxina"
        await pilot.press("2")
        hardware = app.query_one("#hardware-table", DataTable)
        await _settle(pilot, lambda: hardware.has_focus)
        assert app.query_one("#detail", TabbedContent).active == "hardware-pane"
        assert hardware.has_focus
        await pilot.resize_terminal(79, 23)
        app._render()
        assert app.query_one("#resize", Static).display
        await pilot.resize_terminal(80, 24)
        app._render()
        assert not app.query_one("#resize", Static).display


def test_watch_palette_honors_no_color_and_preserves_environment(monkeypatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    app = HPCWatchApp(FakeController(_fleet()))  # type: ignore[arg-type]
    assert app.no_color
    assert os.environ["NO_COLOR"] == "1"


def test_watch_uses_native_ansi_terminal_defaults() -> None:
    app = HPCWatchApp(FakeController(_fleet()))  # type: ignore[arg-type]
    assert app.ansi_color is True
    assert app.current_theme == _TERMINAL_THEME
    assert app.current_theme.ansi
    assert {
        app.current_theme.foreground,
        app.current_theme.background,
        app.current_theme.surface,
        app.current_theme.panel,
    } == {"ansi_default"}
    assert "text-style: reverse" in app.CSS
    source = Path(__file__).parents[1].joinpath("src/compute/watch.py").read_text()
    assert re.search(r"#[0-9a-fA-F]{3,8}", source) is None


def test_many_jobs_scroll_and_cursor_survive_updates() -> None:
    asyncio.run(_many_jobs_scroll_and_cursor_survive_updates())


async def _many_jobs_scroll_and_cursor_survive_updates() -> None:
    controller = FakeController(_fleet(many_jobs=True))
    app = HPCWatchApp(controller)  # type: ignore[arg-type]
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.press("tab", "pagedown")
        table = app.query_one("#jobs-table", DataTable)
        await _settle(pilot, lambda: table.cursor_row > 0)
        assert table.cursor_row > 0
        selected_row = table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value
        old_scroll = table.scroll_y
        controller.snapshot.servers[0].capacity.jobs_pending = 31
        controller.snapshot.servers[0].jobs[0].name = "updated full training name"
        app._render()
        await pilot.pause()
        assert table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value == selected_row
        assert table.scroll_y >= old_scroll
        assert app.selected_name == "vale"
        old_horizontal = table.scroll_x
        await pilot.press(*(["right"] * 10))
        await _settle(pilot, lambda: table.scroll_x > old_horizontal)
        assert table.scroll_x > old_horizontal
        table.move_cursor(row=10)
        await pilot.pause()
        surviving_key = table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value
        old_scroll = table.scroll_y
        del controller.snapshot.servers[0].jobs[:3]
        app._render()
        await pilot.pause()
        assert table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value == surviving_key
        assert table.scroll_y == old_scroll - 3


def test_highlights_only_semantic_cell_changes(monkeypatch) -> None:
    asyncio.run(_highlights_only_semantic_cell_changes(monkeypatch))


async def _highlights_only_semantic_cell_changes(monkeypatch) -> None:
    clock = [100.0]
    monkeypatch.setattr("compute.watch._monotonic", lambda: clock[0])
    controller = FakeController(_fleet())
    app = HPCWatchApp(controller)  # type: ignore[arg-type]
    async with app.run_test(size=(120, 40)) as pilot:
        controller.snapshot.generated_at = NOW + timedelta(seconds=1)
        controller.snapshot.servers[0].probed_at = NOW + timedelta(seconds=1)
        app._render()
        await pilot.press("down", "up")
        await _settle(pilot, lambda: app.selected_name == "vale")
        assert not app._highlight_until
        controller.snapshot.servers[0].capacity.jobs_pending = 9
        app._render()
        key = ("fleet", "vale", "jobs")
        assert app._highlight_until[key] == 102.0
        assert app._display_cache[key][1] == "bold underline"
        clock[0] = 103.0
        app._render()
        assert "underline" not in app._display_cache[key][1]


def test_stale_errors_none_and_remote_markup_are_literal() -> None:
    asyncio.run(_stale_errors_none_and_remote_markup_are_literal())


async def _stale_errors_none_and_remote_markup_are_literal() -> None:
    server = _slurm("vale")
    server.reachable = False
    server.error = "ssh [bold red]timed out[/]"
    server.capacity.gpus_free = None
    server.capacity.jobs_running = None
    server.section_status = {
        "jobs": _status(age_s=900, error="queue [red]failed[/]"),
        "nodes": _status(age_s=900),
        "budget": _status(age_s=900),
    }
    server.jobs[0].name = "model [bold]literal[/]"
    server.alerts = [Alert("raw", message="alert [green]literal[/]")]
    server.budgets = [
        Budget(kind=BudgetKind.QUOTA, grant="a", account="one", used=20, limit=100, unit="node-h"),
        Budget(kind=BudgetKind.QUOTA, grant="b", account="two", used=40, limit=100, unit="node-h"),
    ]
    controller = FakeController(FleetSnapshot(servers=[server]))
    app = HPCWatchApp(controller)  # type: ignore[arg-type]
    async with app.run_test(size=(120, 40)):
        fleet = app.query_one("#fleet", DataTable)
        assert _plain(fleet.get_cell("vale", "state")) == "unreachable"
        assert _plain(fleet.get_cell("vale", "age")) == "15m"  # the counts stay; the row says how old they are
        assert _plain(fleet.get_cell("vale", "available")).startswith("?")
        assert "[bold red]timed out[/]" in _plain(app.query_one("#alerts", Static).render())
        jobs = app.query_one("#jobs-table", DataTable)
        assert _plain(jobs.get_cell("job:vale-0", "name")) == "model [bold]literal[/]"
        budgets = app.query_one("#budget-table", DataTable)
        assert _plain(budgets.get_cell("budget:total:node-h", "grant")) == "Σ active grants"
        assert _plain(budgets.get_cell("budget:total:node-h", "account")) == "across accounts"
        assert "unreachable" in _plain(app.query_one("#budget-note", Static).render())


def test_the_hardware_table_shows_only_what_a_probe_reads() -> None:
    asyncio.run(_the_hardware_table_shows_only_what_a_probe_reads())


async def _the_hardware_table_shows_only_what_a_probe_reads() -> None:
    """No probe reads a card's model, a node's partition or a node's memory, so the table has no
    column for them; a node's last cell is the terminal's own ("3 free")."""
    app = HPCWatchApp(FakeController(FleetSnapshot(servers=[_slurm("vale", jobs=1), _box("elm")])))  # type: ignore[arg-type]
    async with app.run_test(size=(120, 40)) as pilot:
        table = app.query_one("#hardware-table", DataTable)
        assert [_plain(column.label) for column in table.columns.values()] == [
            "NODE", "STATE", "GPU ALLOC", "CPU ALLOC", "FREE", "USERS",
        ]  # fmt: skip
        assert _plain(table.get_cell("node:vale-n1", "util")) == "3 free"  # 5 of 8 GPUs in use
        await pilot.press("down")
        gpu_labels = ["GPU", "STATE", "MEMORY USED", "MEMORY FREE", "UTIL", "USERS"]
        await _settle(pilot, lambda: [_plain(column.label) for column in table.columns.values()] == gpu_labels)
        assert [_plain(column.label) for column in table.columns.values()] == gpu_labels
        assert _plain(table.get_cell("gpu:0", "util")) == "7%"


def test_manual_pause_refresh_and_quit_stop_immediately() -> None:
    asyncio.run(_manual_pause_refresh_and_quit_stop_immediately())


async def _manual_pause_refresh_and_quit_stop_immediately() -> None:
    controller = FakeController(_fleet())
    app = HPCWatchApp(controller)  # type: ignore[arg-type]
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.press("space")
        await _settle(pilot, lambda: controller.paused)
        assert controller.paused
        assert "paused" in _plain(app.query_one("#header", Static).render())
        await pilot.press("r")
        await _settle(pilot, lambda: controller.refresh_calls == 1)
        assert controller.refresh_calls == 1
        await pilot.press("q")
        await _settle(pilot, lambda: controller.stopped)
        assert controller.stopped


def test_refresh_pauses_after_thirty_minutes_without_a_key_and_any_key_resumes(monkeypatch) -> None:
    import compute.watch as watch

    now = [0.0]
    monkeypatch.setattr(watch, "_monotonic", lambda: now[0])
    asyncio.run(_refresh_pauses_after_thirty_minutes_without_a_key_and_any_key_resumes(now))


async def _refresh_pauses_after_thirty_minutes_without_a_key_and_any_key_resumes(now: list[float]) -> None:
    controller = FakeController(_fleet())
    app = HPCWatchApp(controller)  # type: ignore[arg-type]

    def header() -> str:
        return _plain(app.query_one("#header", Static).render())

    async with app.run_test(size=(120, 40)) as pilot:
        now[0] = 30 * 60 - 1
        app._tick()
        assert not controller.paused
        now[0] += 1
        app._tick()
        assert controller.paused and "paused after 30 min without a key" in header()

        await pilot.press("down")  # a key outside the app's own bindings resumes it
        await _settle(pilot, lambda: not controller.paused)
        assert not controller.paused and "paused" not in header()

        now[0] += 30 * 60  # counted from that key, not from the start
        app._tick()
        assert controller.paused
        await pilot.press("space")  # the pause key resumes too: it does not toggle straight back to paused
        await _settle(pilot, lambda: not controller.paused)
        assert not controller.paused

        await pilot.press("space")
        await _settle(pilot, lambda: controller.paused)
        now[0] += 2 * 30 * 60
        app._tick()  # a pause the user asked for is theirs: the header says so, and only space ends it
        assert controller.paused and "30 min" not in header()
        await pilot.press("down")
        assert controller.paused


def test_run_watch_reports_shutdown_diagnostics_after_app_returns(monkeypatch, capsys) -> None:
    import compute.watch as watch
    import compute.watch_state as watch_state

    events: list[str] = []

    class Controller:
        def __init__(self, configs, *, interval, previous) -> None:
            events.append(f"controller:{len(configs)}:{interval}:{previous is None}")

        def finish_stop(self, timeout: float) -> tuple[str, ...]:
            events.append(f"finish:{timeout}")
            return ("vale: cancellation did not finish",)

    class App:
        def __init__(self, controller) -> None:
            events.append("app")

        def run(self) -> None:
            events.append("run")

    monkeypatch.setattr(watch_state, "WatchController", Controller)
    monkeypatch.setattr(watch, "HPCWatchApp", App)
    assert watch.run_watch([object()], interval=2.5) == 1
    assert events == ["controller:1:2.5:True", "app", "run", "finish:1.5"]
    assert "hpc watch: vale: cancellation did not finish" in capsys.readouterr().err


def test_run_watch_finishes_controller_when_app_raises(monkeypatch) -> None:
    import compute.watch as watch
    import compute.watch_state as watch_state

    events: list[str] = []

    class Controller:
        def __init__(self, configs, *, interval, previous) -> None:
            pass

        def finish_stop(self, timeout: float) -> tuple[str, ...]:
            events.append(f"finish:{timeout}")
            return ()

    class App:
        def __init__(self, controller) -> None:
            pass

        def run(self) -> None:
            raise RuntimeError("terminal driver failed")

    monkeypatch.setattr(watch_state, "WatchController", Controller)
    monkeypatch.setattr(watch, "HPCWatchApp", App)
    with pytest.raises(RuntimeError, match="terminal driver failed"):
        watch.run_watch([object()], interval=2.5)
    assert events == ["finish:1.5"]


def test_budget_expiry_and_distinct_accounting_types() -> None:
    quota = _slurm("quota")
    quota.budgets[0].ends = date(2027, 4, 30)
    fairshare = _slurm("share")
    fairshare.budgets = [Budget(kind=BudgetKind.FAIRSHARE, account="cs", fairshare=0.25)]
    disk = _box("disk")
    controller = FakeController(FleetSnapshot(servers=[quota, fairshare, disk]))

    async def check() -> None:
        app = HPCWatchApp(controller)  # type: ignore[arg-type]
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("3")
            table = app.query_one("#budget-table", DataTable)
            await _settle(pilot, lambda: app.query_one("#detail", TabbedContent).active == "budget-pane")
            assert _plain(table.get_cell("budget:0:main:acct", "expiry")) == "2027-04-30"
            await pilot.press("down", "down")
            await _settle(pilot, lambda: app.selected_name == "disk")
            assert app.selected_name == "disk"
            app._sync_detail()
            assert _plain(table.get_cell("budget:0:home:", "unit")) == "disk"
            await pilot.press("up")
            await _settle(pilot, lambda: app.selected_name == "share")
            assert app.selected_name == "share"
            app._sync_detail()
            assert _plain(table.get_cell("budget:0::cs", "unit")) == "fairshare"

    asyncio.run(check())


def test_budget_tab_marks_the_default_grant_only_among_several() -> None:
    several = _slurm("several")
    several.budgets = [
        Budget(kind=BudgetKind.QUOTA, grant="a", account="one", used=20, limit=100, unit="node-h"),
        Budget(kind=BudgetKind.QUOTA, grant="b", account="two", used=40, limit=100, unit="node-h", current=True),
    ]
    single = _slurm("single")
    single.budgets[0].current = True

    # One app per server: the first row is the selected one, so no key press has to land on the
    # fleet table after the tab switch.
    async def grants(server: ServerSnapshot, keys: list[str]) -> list[str]:
        app = HPCWatchApp(FakeController(FleetSnapshot(servers=[server])))  # type: ignore[arg-type]
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("3")
            await _settle(pilot, lambda: app.query_one("#detail", TabbedContent).active == "budget-pane")
            table = app.query_one("#budget-table", DataTable)
            return [_plain(table.get_cell(key, "grant")) for key in keys]

    assert asyncio.run(grants(several, ["budget:0:a:one", "budget:1:b:two"])) == ["a", "b ●"]
    assert asyncio.run(grants(single, ["budget:0:main:acct"])) == ["main"]


def test_the_fleet_table_has_the_terminals_cells_and_alerts_are_listed_once_most_serious_first() -> None:
    quota, down, box = _slurm("quota"), _slurm("down"), _box("box")
    quota.budgets[0].used, quota.budgets[0].limit, quota.budgets[0].severity = 376, 3200, Severity.OK
    quota.budgets[0].burn_per_day, quota.budgets[0].runs_out = 14.0, date(2099, 1, 1)
    quota.alerts = [Alert("jobs_no_estimate", Severity.INFO, "quota: a note")]
    box.budgets[0].free = 518 * 1024**3
    box.alerts = [Alert("grant_ended", Severity.CRIT, "box: ended")]
    down.reachable, down.error = False, "refused"
    down.alerts = [Alert("unreachable", Severity.WARN, "down: unreachable — refused")]
    controller = FakeController(FleetSnapshot(servers=[quota, down, box]))
    controller.last_error = {"down": "refused"}

    async def check() -> None:
        app = HPCWatchApp(controller)  # type: ignore[arg-type]
        async with app.run_test(size=(120, 40)) as pilot:
            fleet = app.query_one("#fleet", DataTable)
            assert [_plain(column.label) for column in fleet.columns.values()] == (
                ["SERVER", "STATUS", "AGE", "RUN / PEND", "NEXT", "FREE CAPACITY", "REMAINING"]  # no grant has an end date
            )
            with ui.plain_color():
                row = terminal.overview_row(quota, NOW, bars=terminal.BAR_WIDTH)  # the dashboard's clock, not the wall's
            assert [_plain(fleet.get_cell("quota", key)) for key in ("age", "next", "available", "budget")] == (
                [row[2], row[5], "███░░░░░ 3 of 8 GPUs", "███████░ 2.8k node-h (88%)"]
            )
            assert row[6] == "███░░░░░ 3 of 8 GPUs"
            assert _plain(fleet.get_cell("box", "budget")) == "██████░░ disk 518G free"  # 80 % of the disk is free
            # The bar has the color of the grant's severity (OK: green), as the `hpc budget` meter has,
            # its empty cells are dim, and the text behind it keeps the cell's own style.
            spans = [(span.start, span.end, str(span.style)) for span in fleet.get_cell("quota", "budget").spans]
            assert spans == [(0, 7, "green"), (7, 8, "dim")]
            alerts = _plain(app.query_one("#alerts", Static).render()).splitlines()
            assert alerts == ["✗ box: ended", "⚠ down: unreachable — refused", "· quota: a note"]
            quota.budgets[0].ends = date(2099, 3, 3)
            app._render()
            assert _plain(fleet.get_cell("quota", "ends")).startswith("2099-03-03")
            await pilot.press("3")
            await _settle(pilot, lambda: app.query_one("#detail", TabbedContent).active == "budget-pane")
            budgets = app.query_one("#budget-table", DataTable)
            assert _plain(budgets.get_cell("budget:0:main:acct", "remaining")) == "2.8k"
            assert _plain(budgets.get_cell("budget:0:main:acct", "runs_out")).endswith("at 14 node-h/d ⚠")

    asyncio.run(check())


def test_the_fleet_table_gives_up_its_bars_before_a_column() -> None:
    quota = _slurm("quota")
    quota.budgets[0].used, quota.budgets[0].limit = 376, 3200
    controller = FakeController(FleetSnapshot(servers=[quota, _box("box")]))

    async def cells(width: int) -> tuple[list[str], str, str]:
        app = HPCWatchApp(controller)  # type: ignore[arg-type]
        async with app.run_test(size=(width, 40)):
            fleet = app.query_one("#fleet", DataTable)
            columns = [_plain(column.label) for column in fleet.columns.values()]
            return columns, _plain(fleet.get_cell("quota", "available")), _plain(fleet.get_cell("quota", "budget"))

    wide, narrow = asyncio.run(cells(120)), asyncio.run(cells(80))
    assert wide[1:] == ("███░░░░░ 3 of 8 GPUs", "███████░ 2.8k node-h (88%)")
    assert narrow[1:] == ("3/8 GPUs free", "2.8k node-h (88%)")  # the terminal's 80-column cells, as before
    assert "NEXT" in wide[0] and "NEXT" in narrow[0]  # the bars went, no column did


def test_legacy_values_errors_and_expired_grants_are_not_presented_as_current() -> None:
    asyncio.run(_legacy_values_errors_and_expired_grants_are_not_presented_as_current())


async def _legacy_values_errors_and_expired_grants_are_not_presented_as_current() -> None:
    legacy = _slurm("legacy")
    legacy.section_status = None
    failed = _slurm("failed")
    failed.budgets = [Budget(kind=BudgetKind.NONE)]
    failed.section_status["budget"] = SectionStatus(last_attempt_at=NOW, error="quota [failed]")
    expired = _slurm("expired")
    expired.budgets = [Budget(kind=BudgetKind.QUOTA, grant="old", used=20, limit=100, unit="node-h", grant_state="expired")]
    controller = FakeController(FleetSnapshot(servers=[legacy, failed, expired]))
    app = HPCWatchApp(controller)  # type: ignore[arg-type]
    async with app.run_test(size=(120, 40)):
        table = app.query_one("#fleet", DataTable)
        assert _plain(table.get_cell("legacy", "age")) == "?"  # one cell for the row's jobs, nodes and budget
        assert _plain(table.get_cell("failed", "state")) == "online"
        assert _plain(table.get_cell("failed", "age")).endswith("!")
        assert _plain(table.get_cell("failed", "budget")) == "?"
        assert _plain(table.get_cell("expired", "budget")).startswith("expired")


def test_terminal_watch_and_the_model_agree_on_a_sections_state() -> None:
    stale, failed, never, offline, legacy, no_nodes = (_slurm(name) for name in "bcdefg")
    stale.section_status["jobs"] = _status(age_s=121)
    stale.section_status["budget"] = _status(age_s=121)  # inside the budget threshold
    failed.section_status["jobs"] = _status(age_s=300, error="boom")
    never.section_status["jobs"] = SectionStatus(last_attempt_at=NOW, error="boom")
    offline.reachable, offline.error, offline.section_status["jobs"] = False, "refused", _status(age_s=300)
    legacy.section_status = None
    no_nodes.node_partitions = None
    cases = [
        (_slurm("a"), "jobs", Freshness.CURRENT, "current"),
        (stale, "jobs", Freshness.STALE, "2m old"),
        (stale, "budget", Freshness.CURRENT, "current"),
        (failed, "jobs", Freshness.FAILED, "5m old; last refresh failed: boom"),
        (never, "jobs", Freshness.NEVER, "failed: boom"),
        (offline, "jobs", Freshness.OFFLINE, "unreachable; last read 5m ago"),
        (legacy, "jobs", Freshness.UNKNOWN, "age unknown"),
        (no_nodes, "nodes", Freshness.NOT_CONFIGURED, "not configured"),
    ]
    for server, section, state, label in cases:
        assert freshness(server, section, NOW)[0] is state
        assert terminal.fresh_label(server, section, NOW) == label

    async def check() -> None:
        servers = list({case[0].name: case[0] for case in cases}.values())
        app = HPCWatchApp(FakeController(FleetSnapshot(servers=servers)))  # type: ignore[arg-type]
        async with app.run_test(size=(120, 40)):
            for server, section, _state, label in cases:  # the note above each detail table is the terminal's label
                app.selected_name = server.name
                app._sync_detail()
                note = app.query_one(f"#{'hardware' if section == 'nodes' else section}-note", Static)
                assert _plain(note.render()) == f"{section} · {label}"

    asyncio.run(check())


def test_the_detail_tables_take_their_cells_and_colors_from_the_terminal() -> None:
    blocked = SlurmJob("7", state="PENDING", blocked=True, severity=Severity.CRIT, queue_rank=3, queue_depth=0)
    server = _slurm("vale")
    server.jobs = [blocked, *server.jobs]
    ended = Budget(
        kind=BudgetKind.QUOTA, grant="old", used=1, limit=10, unit="node-h", ends=date(2026, 7, 1), days_left=-35,
        grant_state="expired", severity=Severity.CRIT,
    )  # fmt: skip
    server.budgets.append(ended)
    jobs = {key: cells for key, cells in _job_rows(server)}
    for job in server.jobs:
        _id, state, _name, _time, starts, queue, _reason, _user = (cell for cell, _, _ in jobs[f"job:{job.job_id}"])
        assert (state, starts, queue) == (terminal.job_state(job), terminal.job_starts(job), terminal.job_queue(job))
    assert jobs["job:7"][1][0].runs == (("PENDING", ("red",)),) and jobs["job:7"][5][0].text == "-"
    expiry = _budget_rows(server, NOW)[1][1][7][0]
    assert expiry == terminal.budget_ends(ended) and expiry.text == "2026-07-01 ENDED"
    server.section_status = {name: _status(age_s=45) for name in server.section_status}  # 45 s old: current
    age = _fleet_cells(server, now=NOW)["age"][0]
    assert age == terminal.age_cell(server, ["jobs", "nodes", "budget"], NOW) and age.runs == (("45s", ("dim",)),)


def test_a_wide_name_gets_a_column_as_wide_as_it_is_on_screen() -> None:
    server = _slurm("計算機クラスタ", jobs=1)
    server.jobs[0].name = "学習ジョブ" * 4

    async def widths() -> tuple[int, int]:
        app = HPCWatchApp(FakeController(FleetSnapshot(servers=[server])))  # type: ignore[arg-type]
        async with app.run_test(size=(160, 40)):
            fleet, jobs = app.query_one("#fleet", DataTable), app.query_one("#jobs-table", DataTable)
            return (
                next(column.width for key, column in fleet.columns.items() if key.value == "server"),
                next(column.width for key, column in jobs.columns.items() if key.value == "name"),
            )

    assert asyncio.run(widths()) == (14, 40)


def test_ages_in_the_dashboard_follow_its_own_clock(monkeypatch) -> None:
    monkeypatch.setattr("compute.watch._now", lambda: NOW + timedelta(minutes=16))

    async def age() -> str:
        app = HPCWatchApp(FakeController(FleetSnapshot(servers=[_slurm("vale")])))  # type: ignore[arg-type]
        async with app.run_test(size=(120, 40)):
            return _plain(app.query_one("#fleet", DataTable).get_cell("vale", "age"))

    assert asyncio.run(age()) == "16m"
