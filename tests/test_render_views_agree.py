"""The terminal, ``hpc watch`` and the HTML page show the same cells in the same colors.

The fixture fleet and a few hand-made rows (a blocked job, an ended grant, grants at 80 %, 92 % and
99 % used, a fairshare factor of 0.3, a cluster with nodes and no GPUs, a limit of 0) are rendered by
all three, and every overview cell, every grant's meter and every job's state is compared: the text,
and the color or, in the page, the severity class.
"""

from datetime import date, datetime, timezone
from html.parser import HTMLParser

import pytest
from conftest import FakeFleet
from test_render_terminal import ROUTES

from compute import collect, config
from compute.model import Budget, BudgetKind, Capacity, FleetSnapshot, SectionStatus, ServerSnapshot, Severity, SlurmJob
from compute.probes import budget as budget_probe
from compute.probes import ssh
from compute.render import html, terminal, ui
from compute.watch import _budget_rows, _fleet_cells, _job_rows

TODAY = date(2026, 8, 5)
NOW = datetime.now(timezone.utc)


@pytest.fixture(autouse=True)
def plain_color():
    ui.set_color_mode("never")
    yield
    ui.set_color_mode("auto")


def _grant(name: str, used: float, limit: float = 100.0, **fields) -> Budget:
    grant = Budget(BudgetKind.QUOTA, grant=name, used=used, limit=limit, unit="node-h", frac=used / limit if limit else 0.0)
    for key, value in fields.items():
        setattr(grant, key, value)
    grant.severity = budget_probe.budget_severity(grant)
    return grant


def _server(name: str, budgets: list[Budget], **fields) -> ServerSnapshot:
    server = ServerSnapshot(
        name,
        reachable=True,
        probed_at=NOW,
        capacity=Capacity(jobs_running=0, jobs_pending=0),
        budgets=budgets,
        section_status={section: SectionStatus(NOW, NOW) for section in ("jobs", "nodes", "budget")},
    )
    for key, value in fields.items():
        setattr(server, key, value)
    return server


def _fairshare() -> Budget:
    account = Budget(BudgetKind.FAIRSHARE, grant="share", fairshare=0.3)
    account.severity = budget_probe.budget_severity(account)
    return account


#: Hand-made rows: ``(server, the color of its grant's meter, the HTML class of its grant's row)``.
HAND_MADE = [
    (_server("used80", [_grant("g80", 80.0)]), "green", "sev-ok"),
    (_server("used92", [_grant("g92", 92.0)]), "yellow", "sev-warn"),
    (_server("used99", [_grant("g99", 99.0)]), "red", "sev-crit"),
    (_server("share", [_fairshare()]), "yellow", "sev-info"),
    (
        _server("ended", [_grant("old", 10.0, ends=date(2026, 7, 1), days_left=-35, grant_state="expired")]),
        "red",
        "sev-crit",
    ),
    (_server("nolimit", [_grant("zero", 0.0, limit=0.0)]), None, "sev-ok"),
]


@pytest.fixture
def fleet(monkeypatch, probe_text, fixture_dir):
    monkeypatch.setattr(ssh, "run", FakeFleet(probe_text, ROUTES).run)
    clusters = {c.name: c for c in config.load_clusters(fixture_dir)}
    snapshot = collect.collect([clusters[n] for n in ["deucalion", "meluxina", "vale", "elm", "oak"]], today=TODAY)
    blocked = SlurmJob("7", state="PENDING", reason="AssocGrpBillingMinutes", blocked=True, severity=Severity.CRIT)
    cpu = _server("cpu", [_grant("cpu", 10.0)], node_partitions=["cpu"], jobs=[blocked])
    cpu.capacity = Capacity(nodes_total=10, nodes_idle=3, jobs_running=0, jobs_pending=1)
    snapshot.servers += [cpu, *(server for server, _color, _class in HAND_MADE)]
    return snapshot


class _Tables(HTMLParser):
    """Every table of a page as ``(headers, [(row class, [cell texts])])``."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[tuple[list[str], list[tuple[str, list[str]]]]] = []
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append(([], []))
        elif tag == "tr" and self.tables:
            self.tables[-1][1].append((dict(attrs).get("class") or "", []))
        elif tag in ("td", "th"):
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            text = "".join(self._cell)
            headers, rows = self.tables[-1]
            (headers if tag == "th" else rows[-1][1]).append(text)
            self._cell = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def _page_tables(snapshot: FleetSnapshot) -> list[tuple[list[str], list[tuple[str, list[str]]]]]:
    parser = _Tables()
    parser.feed(html.render(snapshot, now=NOW, host="h"))
    return [(headers, [(cls, cells) for cls, cells in rows if cells]) for headers, rows in parser.tables]


def test_the_overview_has_the_same_cells_and_colors_in_all_three_views(fleet):
    overview = _page_tables(fleet)[0]
    page_rows = {cells[0]: cells for _class, cells in overview[1]}
    for server in fleet.servers:
        ui.set_color_mode("always")
        printed = terminal.overview_row(server, NOW, bars=terminal.BAR_WIDTH)
        dashboard = _fleet_cells(server, now=NOW, bars=terminal.BAR_WIDTH)
        cells = [dashboard[key][0] for key in ("state", "age", "next", "available", "budget", "ends")]
        assert [str(cell) for cell in cells] == [printed[i] for i in (1, 2, 5, 6, 7, 8)], server.name
        ui.set_color_mode("never")
        plain = terminal.overview_row(server, NOW, bars=terminal.BAR_WIDTH)
        assert page_rows[server.name] == plain, server.name
        assert [cell.text for cell in cells] == [plain[i] for i in (1, 2, 5, 6, 7, 8)]
        assert dashboard["jobs"][0].text == f"{plain[3]} / {plain[4]}"
    by_name = {s.name: terminal.overview_row(s, NOW, bars=terminal.BAR_WIDTH) for s in fleet.servers}
    assert by_name["cpu"][6] == "██░░░░░░ 3 of 10 nodes idle"
    assert by_name["nolimit"][7] == "0 node-h"


def test_a_grants_meter_color_matches_its_severity_class_in_every_view(fleet):
    headers, rows = _page_tables(fleet)[-1]
    assert headers[:2] == ["SERVER", "GRANT"]
    page_class = {cells[1]: cls for cls, cells in rows}
    for server, color, css_class in HAND_MADE:
        grant = server.budgets[0]
        assert page_class[grant.grant] == css_class == html.sev_class(grant.severity), grant.grant
        ui.set_color_mode("always")
        meter = terminal.budget_usage(grant, server)
        ui.set_color_mode("never")
        if color is None:  # no share, so no meter and no percentage anywhere
            assert "█" not in meter and "%" not in meter
            assert _budget_rows(server, NOW)[0][1][4][0] == "—"
            assert "%" not in "".join(next(cells for cls, cells in rows if cells[1] == grant.grant))
            continue
        assert meter.startswith(f"\033[{ui._ANSI[color]}m█"), grant.grant
        if grant.grant_state != "expired":  # an ended grant leaves nothing to draw in REMAINING
            bar = _fleet_cells(server, now=NOW, bars=terminal.BAR_WIDTH)["budget"][0]
            assert bar.runs[0][1] == (color,), grant.grant


def test_a_blocked_job_and_an_ended_grant_read_and_color_alike_in_every_view(fleet):
    cpu = next(s for s in fleet.servers if s.name == "cpu")
    tables = _page_tables(fleet)
    jobs = next(rows for headers, rows in tables if "JOBID" in headers and any(cells[0] == "7" for _cls, cells in rows))
    page_class, page_cells = next((cls, cells) for cls, cells in jobs if cells[0] == "7")
    dashboard = _job_rows(cpu)[0][1][1][0]
    assert page_class == "sev-crit" and page_cells[1] == dashboard.text == "PENDING"
    ui.set_color_mode("always")
    assert terminal.slurm_job_rows(cpu)[0][1] == str(dashboard) == ui.c("PENDING", "red")

    ended = next(s for s in fleet.servers if s.name == "ended")
    expiry = _budget_rows(ended, NOW)[0][1][7][0]
    assert str(expiry) == terminal.budget_table(FleetSnapshot(servers=[ended]), now=NOW)[1][0][-1]
    assert expiry.runs[-1] == ("ENDED", ("red",))
    ui.set_color_mode("never")
    headers, rows = tables[-1]
    assert next(cells for _cls, cells in rows if cells[1] == "old")[headers.index("ENDS")] == expiry.text == "2026-07-01 ENDED"
