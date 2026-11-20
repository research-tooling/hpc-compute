"""A budget number that is not finite (``nan``, ``inf``), as an old cache file may hold one: every view
renders it without raising, with no bar and no percentage, and ``--json`` writes it as ``null``."""

import json
import math
import re
from datetime import datetime, timezone

import pytest

from compute import cache, cli, config
from compute.model import Budget, BudgetKind, Capacity, FleetSnapshot, Kind, SectionStatus, ServerSnapshot
from compute.render import html, jsonout, terminal, ui
from compute.watch import _budget_rows, _fleet_cells

NOW = datetime.now(timezone.utc)


def _server(name: str, budgets: list[Budget], kind: Kind = Kind.SLURM) -> ServerSnapshot:
    return ServerSnapshot(
        name,
        kind=kind,
        reachable=True,
        probed_at=NOW,
        capacity=Capacity(jobs_running=0, jobs_pending=0),
        budgets=budgets,
        section_status={section: SectionStatus(NOW, NOW) for section in ("jobs", "budget")},
    )


def _fleet() -> FleetSnapshot:
    quota = BudgetKind.QUOTA
    return FleetSnapshot(
        generated_at=NOW,
        servers=[
            _server("c-used", [Budget(quota, grant="g1", account="proj-1", used=math.nan, limit=140.0, unit="node-h")]),
            _server("c-over", [Budget(quota, grant="g2", account="proj-2", used=math.inf, limit=140.0, unit="node-h")]),
            _server("c-limit", [Budget(quota, grant="g3", account="proj-3", used=10.0, limit=math.inf, unit="node-h")]),
            _server(
                "c-two",
                [
                    Budget(quota, grant="a", account="proj-4", used=math.nan, limit=100.0, unit="node-h", current=True),
                    Budget(quota, grant="b", account="proj-5", used=10.0, limit=100.0, unit="node-h"),
                ],
            ),
            _server("c-share", [Budget(BudgetKind.FAIRSHARE, grant="s", account="proj-6", fairshare=math.nan)]),
            _server("w-disk", [Budget(BudgetKind.DISK, used=math.nan, limit=1e12, free=math.inf, frac=math.nan)], Kind.BOX),
        ],
    )


@pytest.fixture(autouse=True)
def plain_color():
    ui.set_color_mode("never")
    yield
    ui.set_color_mode("auto")


def test_a_share_that_is_not_finite_fills_no_cell():
    for share in (math.nan, math.inf, -math.inf):
        assert ui.gauge_cells(share, 8) in (0, 8) and ui.gauge_cells(math.nan, 8) == 0
        assert ui.bar(math.nan).text == "░" * 10
    assert ui.share_of(math.nan, 100.0) is None and ui.share_of(10.0, math.inf) is None and ui.share_of(1.0, 0.0) is None
    assert terminal.percent_left(math.nan, 140.0) is None and terminal.percent_left(10.0, math.inf) is None
    assert terminal.amount_left(math.nan, 140.0) == "?" and ui.human_h(math.inf) == "?" and ui.bytes_h(math.nan) == "?"


def test_every_terminal_view_renders_a_budget_that_is_not_finite_without_a_bar_or_a_percentage():
    snapshot = _fleet()
    texts = [
        terminal.render_overview(snapshot, width=200),
        terminal.render_overview(snapshot, detail=True, width=200),
        terminal.render_budget(snapshot, width=200),
        terminal.render_budget(snapshot, width=60),
        html.render(snapshot, now=NOW),
        html.render_text(snapshot, now=NOW),
    ]
    for text in texts:
        assert re.search(r"\bnan\b|\binf\b|\?%", text.lower()) is None
    budget = terminal.render_budget(snapshot, width=200)
    row = next(line for line in budget.splitlines() if line.startswith("c-used"))
    assert "?/140 node-h" in row and "█" not in row and "░" not in row and "%" not in row
    for server in snapshot.servers:
        assert terminal.budget_left(server) is None or math.isfinite(terminal.budget_left(server)[0])
        _fleet_cells(server, now=NOW, bars=terminal.BAR_WIDTH)
        for _key, cells in _budget_rows(server, NOW):
            assert all(cell is not None for cell, _semantic, _style in cells)


def test_json_writes_a_number_that_is_not_finite_as_null():
    text = jsonout.dumps(_fleet())
    doc = json.loads(text, parse_constant=lambda name: pytest.fail(f"{name} is not JSON"))
    assert doc["servers"][0]["budgets"][0]["used"] is None
    assert doc["servers"][2]["budgets"][0]["limit"] is None


def test_a_cache_file_holding_nan_is_shown_by_every_cached_command(tmp_path, monkeypatch, capsys):
    """``cache.write`` keeps Python's ``NaN`` in the file, as a cache written before the parser refused it does."""
    directory = tmp_path / "clusters"
    directory.mkdir()
    for server in _fleet().servers:
        scheduler = "none" if server.kind is Kind.BOX else "slurm"
        (directory / f"{server.name}.yaml").write_text(f"name: {server.name}\nscheduler: {scheduler}\n")
    monkeypatch.setenv(config.CONFIG_ENV, str(directory))
    monkeypatch.setenv(html.DATA_ENV, str(tmp_path / "data"))
    cache.write(_fleet())
    assert "NaN" in cache.cache_path().read_text()
    for argv in (["--cached"], ["-d", "--cached"], ["budget", "--cached"], ["html", "--cached"]):
        assert cli.main([*argv, "--color", "never"]) == 0, capsys.readouterr()
        assert "error" not in capsys.readouterr().err
    assert cli.main(["--cached", "--json"]) == 0
    json.loads(capsys.readouterr().out, parse_constant=lambda name: pytest.fail(f"{name} is not JSON"))
