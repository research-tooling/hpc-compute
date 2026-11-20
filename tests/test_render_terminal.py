"""The terminal views, frozen as golden files.

Golden files rather than assertions about substrings: what this renderer must keep is the look of
the whole screen — column widths, the dim separators, where the blank lines fall — and a substring
assertion cannot see that. Every golden here is rendered from the redacted fixtures (never from live
output), with color forced off and, for the two main views, forced on so the escapes are visible
in the file and a color regression shows up as a diff.

To rewrite them:  uv run --group dev pytest --update-golden  — then read the diff.
"""

from datetime import date, datetime, timedelta, timezone

import pytest
from conftest import FakeFleet

from compute import collect, config
from compute.model import (
    Alert,
    Budget,
    BudgetKind,
    Capacity,
    FleetSnapshot,
    Kind,
    NodeRow,
    SectionStatus,
    ServerSnapshot,
    Severity,
)
from compute.probes import budget as budget_probe
from compute.probes import ssh
from compute.render import terminal, ui

TODAY = date(2026, 8, 5)


#: (alias, probe kind) -> recorded fixture. Everything else answers "connection refused".
ROUTES = {
    ("vale", "queue"): "queue/vale_queue.txt",
    ("vale", "nodes"): "nodes/vale_sinfo.txt",
    ("vale", "budget"): "budget/vale_probe.txt",
    ("meluxina", "queue"): "queue/meluxina_queue.txt",
    ("meluxina", "budget"): "budget/meluxina_probe.txt",
    ("deucalion", "queue"): "queue/deucalion_queue.txt",
    ("deucalion", "budget"): "budget/deucalion_probe.txt",
    ("vega", "budget"): "budget/vega_probe.txt",
    ("altiplano", "budget"): "budget/altiplano_probe.txt",
    ("vie-musica", "budget"): "budget/musica-vie_probe.txt",
    ("inn-musica", "budget"): "budget/musica-inn_probe.txt",
    ("lnz-musica", "budget"): "budget/musica-lnz_probe.txt",
    ("elm", "cards"): "gpu/elm_cards.txt",
    ("elm", "procs"): "gpu/elm_procs.txt",
    ("elm", "disk"): "disk/elm_df.txt",
    ("oak", "cards"): "gpu/oak_cards.txt",
    ("oak", "procs"): "gpu/oak_procs.txt",
    # elm and oak mount the same export, so the identical disk numbers are correct, not a copy-paste.
    ("oak", "disk"): "disk/elm_df.txt",
}


@pytest.fixture(autouse=True)
def plain_color():
    """Every test starts with color off; the ones that want escapes ask for them explicitly."""
    ui.set_color_mode("never")
    yield
    ui.set_color_mode("auto")


@pytest.fixture
def fake_fleet(monkeypatch, probe_text):
    monkeypatch.setattr(ssh, "run", FakeFleet(probe_text, ROUTES).run)


@pytest.fixture
def clusters(fixture_dir):
    return {c.name: c for c in config.load_clusters(fixture_dir)}


#: The servers of ``ROUTES`` with a queue or cards to read, in the order the views print them:
#: clusters, then boxes. ``scripts/render_screenshots.py`` renders the same fleet.
FLEET = ("deucalion", "meluxina", "vale", "elm", "oak")


@pytest.fixture
def fleet(fake_fleet, clusters):
    """The whole redacted fleet, in the order the views print it: clusters, then boxes."""
    return collect.collect([clusters[n] for n in FLEET], today=TODAY)


# --------------------------------------------------------------------------- the views
def test_overview_matches_the_golden(fleet, golden):
    golden("overview.txt", terminal.render_overview(fleet))


def test_overview_in_color_matches_the_golden(fleet, golden):
    ui.set_color_mode("always")
    text = terminal.render_overview(fleet)
    assert "\033[" in text
    golden("overview_color.txt", text)


def test_overview_with_detail_matches_the_golden(fleet, golden):
    golden("overview_detail.txt", terminal.render_overview(fleet, detail=True))


def test_overview_with_detail_in_color_matches_the_golden(fleet, golden):
    ui.set_color_mode("always")
    golden("overview_detail_color.txt", terminal.render_overview(fleet, detail=True))


def test_jobs_view_matches_the_golden(fleet, golden):
    golden("jobs.txt", terminal.render_jobs(fleet))


def test_nodes_view_matches_the_golden(fake_fleet, clusters, golden):
    snap = collect.collect([clusters["vale"]], (collect.NODES,), today=TODAY)
    golden("nodes.txt", terminal.render_nodes(snap))


def test_gpus_view_matches_the_golden(fake_fleet, clusters, golden):
    snap = collect.collect([clusters["elm"], clusters["oak"]], (collect.GPUS,), today=TODAY)
    golden("gpus.txt", terminal.render_gpus(snap))


def test_budget_view_matches_the_golden(fake_fleet, clusters, golden):
    # vega and altiplano join here (and only here): they are the sentinel-bearing probes (altiplano's
    # recorded probe is the bare sentinel — a grant with nothing spent yet, dated end), and their
    # queues have no fixture, so adding them to the shared `fleet` would put empty rows in four
    # other goldens.
    order = ["deucalion", "meluxina", "vale", "vega", "altiplano", "musica-vie", "musica-inn", "musica-lnz", "elm", "oak"]
    snap = collect.collect([clusters[n] for n in order], (collect.BUDGET,), today=TODAY)
    golden("budget.txt", terminal.render_budget(snap))


# --------------------------------------------------------------------------- degraded rows
@pytest.fixture
def degraded(fake_fleet, clusters):
    """The three ways a row can be thin: no answer, marked out of service, nothing configured."""
    down = config.parse_cluster({"name": "down", "ssh": "down", "budget_probe": "q"}, stem="down")
    gone = config.parse_cluster(
        {"name": "gone", "ssh": "gone", "status": "access_expired", "status_note": "login certificate lapsed"},
        stem="gone",
    )
    return collect.collect([down, gone, clusters["sparse"]], today=TODAY)


def test_a_degraded_fleet_still_renders_every_row(degraded, golden):
    golden("overview_degraded.txt", terminal.render_overview(degraded, detail=True))


def test_an_unreachable_server_shows_the_ssh_error(degraded):
    text = terminal.render_overview(degraded)
    assert "Connection refused" in text  # the error, not a bare dash


def test_a_disabled_server_says_why_and_is_never_called_unreachable(degraded):
    text = terminal.render_budget(degraded)
    assert "login certificate lapsed" in text
    assert "Connection refused" not in text.splitlines()[2]


def test_a_server_with_no_probe_configured_says_so(degraded):
    assert "n/a" in terminal.render_overview(degraded)


def test_failed_budget_without_a_previous_success_is_unknown(degraded):
    text = terminal.render_overview(degraded)
    row = next(line for line in text.splitlines() if line.startswith("down "))
    assert "no probe configured" not in row
    assert "*" not in row


def test_jobs_totals_count_retained_rows_and_say_how_old_they_are(fleet):
    now = datetime.now(timezone.utc) + timedelta(minutes=14)
    for server in fleet.servers:
        server.reachable = False
        server.error = "connection timed out"
    text = terminal.render_jobs(fleet, now=now)
    tail = text[text.rindex("── ") :]
    assert "19 running · 5 pending · across 5 server(s)" in tail and tail.endswith("oldest data 14m")
    assert "GPU mem" in tail
    assert "CURRENT" not in text and "*" not in text


# --------------------------------------------------------------------------- budget cells
def _quota(used, *, ends=None, state="active", current=False):
    """A metered grant of 1600 node-h, with the share used and the severity the collector gives it."""
    grant = Budget(BudgetKind.QUOTA, used=used, limit=1600.0, unit="node-h", frac=used / 1600.0, ends=ends, grant_state=state)
    grant.current = current
    grant.severity = budget_probe.budget_severity(grant)
    return grant


def test_the_remaining_cell_shows_the_total_and_the_grant_that_runs_out_first(fleet):
    three = ServerSnapshot("x", budgets=[_quota(300.0), _quota(1588.0), _quota(100.0)])
    assert str(terminal.budget_cell(three)) == "2.8k node-h (worst 12)"  # 1300 + 12 + 1500 left
    assert str(terminal.budget_cell(ServerSnapshot("x", budgets=[_quota(300.0)]))) == "1.3k node-h (81%)"
    # An ended grant has nothing left to spend, and is not what the next job would be billed to.
    assert str(terminal.budget_cell(ServerSnapshot("x", budgets=[_quota(1600.0, state="expired"), _quota(100.0)]))) == (
        "1.5k node-h (94%)"
    )
    vale = next(s for s in fleet.servers if s.name == "vale")
    assert [(round(b.fairshare, 3), b.current) for b in vale.budgets] == [(0.25, True), (0.05, False)]
    assert str(terminal.budget_cell(vale)) == "fairshare 0.250 (default of 2)"
    vale.budgets[0].current = False  # no default account marked: the lowest factor, as for metered grants
    assert str(terminal.budget_cell(vale)) == "fairshare 0.050 (worst of 2)"


def test_the_remaining_cell_names_the_default_account_beside_the_total_while_its_grant_is_live():
    spent = [_quota(1590.0), _quota(1570.0)]
    three = ServerSnapshot("x", budgets=[*spent, _quota(0.0, current=True)])
    assert str(terminal.budget_cell(three)) == "1.6k node-h (default 1.6k)"  # 10 + 30 + 1600 left
    assert str(terminal.budget_cell(ServerSnapshot("x", budgets=[_quota(300.0, current=True)]))) == "1.3k node-h (81%)"
    # The default account's grant has ended: the next job is not billed to it, so the emptiest live grant shows.
    ended = ServerSnapshot("x", budgets=[*spent, _quota(0.0, state="expired", current=True)])
    assert str(terminal.budget_cell(ended)) == "40 node-h (worst 10)"
    # A default account that is itself nearly spent stays visible beside a large total (`budget_high` names the grant).
    assert str(terminal.budget_cell(ServerSnapshot("x", budgets=[_quota(1590.0, current=True), _quota(0.0)]))) == (
        "1.6k node-h (default 10)"
    )
    # Grants in different units have no total: the default (or worst) grant alone, with the count.
    mixed = [_quota(1590.0, current=True), Budget(BudgetKind.QUOTA, used=10.0, limit=100.0, unit="gpu-h")]
    assert str(terminal.budget_cell(ServerSnapshot("x", budgets=mixed))) == "10 node-h (1%; default of 2)"


def test_a_fairshare_cell_takes_the_color_of_the_account_it_shows(fleet):
    vale = next(s for s in fleet.servers if s.name == "vale")
    reduced, low = vale.budgets
    assert (reduced.current, reduced.severity, low.severity) == (True, Severity.INFO, Severity.WARN)
    ui.set_color_mode("always")
    by_default = str(terminal.budget_cell(vale))
    reduced.current = False
    by_worst = str(terminal.budget_cell(vale))
    assert by_default == ui.c("fairshare 0.250 (default of 2)", *terminal._fairshare_style(reduced))
    assert by_worst == ui.c("fairshare 0.050 (worst of 2)", *terminal._fairshare_style(low))
    assert terminal._fairshare_style(reduced) != terminal._fairshare_style(low)


def test_the_budget_table_marks_the_default_account_among_several_grants(fake_fleet, clusters):
    order = ["deucalion", "altiplano", "elm"]
    snap = collect.collect([clusters[n] for n in order], (collect.BUDGET,), today=TODAY)
    _headers, rows = terminal.budget_table(snap)
    # One grant (altiplano) has nothing to be told apart from, and neither has the total row.
    assert [row[1] for row in rows] == ["proj1 ●", "proj2", "total (across grants)", "acct1", "(workstation)"]


def test_a_pooled_row_shows_used_and_its_pool_and_stays_out_of_the_total_and_the_remaining_cell():
    pooled = Budget(BudgetKind.POOLED, used=12.0, unit="gpu-h", pool="musica-vie", grant_state="unknown")
    server = ServerSnapshot("musica-inn", budgets=[_quota(100.0), _quota(200.0), pooled])
    assert terminal.quota_sum(server) == (300.0, 3200.0, "node-h")
    headers, rows = terminal.budget_table(FleetSnapshot(servers=[server]))
    pooled_row = rows[2]
    assert headers[:4] == ["SERVER", "GRANT", "REMAINING", "USAGE"]
    assert pooled_row[2:4] == ["musica-vie pool", "12 gpu-h used"]
    assert "%" not in "".join(pooled_row)
    assert str(terminal.budget_cell(ServerSnapshot("musica-inn", budgets=[pooled]))) == "musica-vie pool"


@pytest.mark.parametrize(
    ("used", "state", "color"),
    [(1280.0, "active", "green"), (1472.0, "active", "yellow"), (1584.0, "active", "red"), (160.0, "expired", "red")],
)
def test_a_grants_meter_has_the_color_of_its_severity_in_the_overview_and_in_hpc_budget(used, state, color):
    """80 %, 92 % and 99 % used and an ended grant: OK, a warning (from 90 %), critical twice (from 98 %, and
    once ended; ``probes.budget``)."""
    grant = _quota(used, state=state)
    server = ServerSnapshot("x", budgets=[grant])
    ui.set_color_mode("always")
    filled = f"\033[{ui._ANSI[color]}m█"
    assert terminal.budget_usage(grant, server).startswith(filled)
    if state == "active":  # an ended grant has no REMAINING bar: nothing of it is left to spend
        assert terminal.overview_row(server, bars=terminal.BAR_WIDTH)[7].startswith(filled)


def test_a_fairshare_meter_has_the_color_of_its_band_in_the_overview_and_in_hpc_budget():
    account = Budget(BudgetKind.FAIRSHARE, grant="g", fairshare=0.3)
    account.severity = budget_probe.budget_severity(account)
    server = ServerSnapshot("x", budgets=[account])
    ui.set_color_mode("always")
    assert terminal._fairshare_style(account) == ("yellow",)  # 0.3 is a reduced factor
    assert terminal.overview_row(server, bars=terminal.BAR_WIDTH)[7].startswith("\033[33m█")
    assert terminal.budget_usage(account, server).startswith("\033[33m█")


def test_a_grant_with_no_positive_limit_has_no_share_and_large_numbers_keep_their_suffix():
    for limit in (0.0, -100.0):
        grant = Budget(BudgetKind.QUOTA, grant="g", used=0.0, limit=limit, unit="node-h", frac=0.0)
        server = ServerSnapshot("x", budgets=[grant])
        assert terminal.budget_left(server) is None
        assert terminal.overview_row(server, bars=terminal.BAR_WIDTH)[7] == "0 node-h"
        assert terminal.budget_usage(grant, server) == f"0/{ui.human_h(limit)} node-h"
        _headers, rows = terminal.budget_table(FleetSnapshot(servers=[server]))
        assert "%" not in "".join(rows[0]) and "█" not in "".join(rows[0])
        assert terminal.budget_left(ServerSnapshot("x", budgets=[grant, grant])) is None  # nor has their total
    assert [ui.human_h(n) for n in (999, 1600, 12_500, 5e8, 1e9, 2.5e12)] == ["999", "1.6k", "12k", "500M", "1.0G", "2500G"]
    huge = Budget(BudgetKind.QUOTA, grant="g", used=5e8, limit=1e9, unit="node-h", frac=0.5)
    assert terminal.budget_usage(huge, ServerSnapshot("x", budgets=[huge])).endswith("500M/1.0G node-h")


def test_the_overview_drops_the_grant_count_before_a_cell_wraps(fleet):
    """With an ENDS date in the table, the parenthetical naming one grant is what pushes it past the terminal width."""
    vale = next(s for s in fleet.servers if s.name == "vale")
    vale.budgets = [
        Budget(BudgetKind.QUOTA, used=99976.0, limit=100000.0, unit="gpu-core-h", ends=date(2027, 6, 30)),
        Budget(BudgetKind.QUOTA, used=99919.0, limit=100000.0, unit="gpu-core-h"),
    ]
    assert str(terminal.budget_cell(vale)) == "105 gpu-core-h (worst 24)"
    assert "105 gpu-core-h (worst 24)" in terminal.render_overview(fleet, width=140)  # room enough: the parenthetical stays
    lines = terminal.render_overview(fleet, width=105).splitlines()
    assert max(map(ui.display_width, lines)) <= 105
    assert "(worst" not in "\n".join(lines)
    assert "105 gpu-core-h" in "\n".join(lines)  # the total stays; only the parenthetical goes
    vale.budgets[1].current = True  # the same for the default account's parenthetical, at both widths that shorten cells
    assert "105 gpu-core-h (default 81)" in terminal.render_overview(fleet, width=140)
    for width in (105, 80):
        text = terminal.render_overview(fleet, width=width)
        assert max(map(ui.display_width, text.splitlines())) <= width
        assert "105 gpu-core-h" in text and "(default" not in text


# --------------------------------------------------------------------------- the overview's bars
def test_a_gauge_fills_with_what_is_left_and_is_never_empty_while_something_is():
    assert str(ui.gauge(1.0)) == "████████" and str(ui.gauge(0.0)) == "░░░░░░░░"
    assert str(ui.gauge(9 / 28)) == "███░░░░░"
    assert str(ui.gauge(0.95)) == "███████░"  # full only when everything is left
    assert str(ui.gauge(1 / 316)) == "█░░░░░░░"  # one free GPU is not "none"
    assert str(ui.gauge(0.5, width=5)) == "██░░░"  # round-half-even, as `ui.bar` rounds
    assert [ui.gauge_cells(x, 8) for x in (-1.0, 0.0, 0.001, 2.0)] == [0, 0, 1, 8]


def test_a_meter_is_full_only_for_the_whole_and_empty_only_for_nothing():
    assert str(ui.gauge(27 / 28)) == "███████░"  # one GPU in use
    assert str(ui.gauge(0.97, width=terminal.BAR_NARROW)) == "████░"
    assert str(ui.gauge(0.01, width=terminal.BAR_NARROW)) == "█░░░░"
    assert str(ui.bar(0.964)) == "█████████░"  # `hpc budget`'s meter of the share used, by the same rule
    assert str(ui.bar(0.004)) == "█░░░░░░░░░"
    assert (str(ui.bar(1.0)), str(ui.bar(0.0))) == ("██████████", "░░░░░░░░░░")


def test_the_remaining_bar_shows_the_first_quantity_the_cell_prints(fleet):
    def left(budgets, **kwargs):
        return terminal.budget_left(ServerSnapshot("x", budgets=budgets, **kwargs))

    # Several grants in one unit: the total (1300 + 12 + 1500 of 4800), not the grant in the parenthetical,
    # in the color of the most alarming grant in it (1588 of 1600 used: critical).
    share, style = left([_quota(300.0), _quota(1588.0), _quota(100.0)])
    assert (round(share, 4), style) == (round(2812 / 4800, 4), ("red",))
    # One grant, and an ended grant beside a live one: the live grant.
    assert left([_quota(300.0)]) == (1 - 300 / 1600, ("green",))
    assert left([_quota(1600.0, state="expired"), _quota(100.0)]) == (1 - 100 / 1600, ("green",))
    # Different units have no total: the grant the cell names (the default account), in its severity's color.
    mixed = [_quota(1590.0, current=True), Budget(BudgetKind.QUOTA, used=10.0, limit=100.0, unit="gpu-h")]
    share, style = left(mixed)
    assert (share, style) == (pytest.approx(10 / 1600), ("red",))
    assert left([_quota(1300.0)])[1] == ("green",)  # 81 % used is below the collector's warning level
    # Fairshare: the factor of the account the cell names, in that account's color.
    vale = next(s for s in fleet.servers if s.name == "vale")
    assert terminal.budget_left(vale) == (vale.budgets[0].fairshare, terminal._fairshare_style(vale.budgets[0]))
    vale.budgets[0].current = False
    assert terminal.budget_left(vale) == (vale.budgets[1].fairshare, terminal._fairshare_style(vale.budgets[1]))
    # A box: the free share of its disk.
    elm = next(s for s in fleet.servers if s.name == "elm")
    assert terminal.budget_left(elm) == (1 - elm.budgets[0].frac, ("green",))
    # Nothing to draw: a pooled allocation, no live grant, a failed probe, a server out of service.
    pooled = Budget(BudgetKind.POOLED, used=12.0, unit="gpu-h", pool="musica-vie", grant_state="unknown")
    assert left([pooled]) is None
    assert left([_quota(1600.0, state="expired")]) is None
    assert left([Budget(BudgetKind.ERROR, note="probe failed")]) is None
    assert left([]) is None
    assert left([_quota(300.0)], status="disabled") is None


def test_the_free_capacity_bar_shows_free_gpus_or_free_gpu_memory(fleet):
    by_name = {s.name: s for s in fleet.servers}
    assert terminal.capacity_left(by_name["vale"])[0] == 9 / 28
    assert round(terminal.capacity_left(by_name["elm"])[0], 2) == 0.95  # 76G of 80G
    assert terminal.capacity_left(by_name["oak"])[0] == 1.0
    assert terminal.capacity_left(by_name["deucalion"]) is None  # no node table: no count
    assert terminal.capacity_left(ServerSnapshot("x", capacity=by_name["vale"].capacity.__class__(gpus_total=8))) is None


def test_a_cluster_with_nodes_and_no_gpus_shows_its_idle_nodes():
    server = ServerSnapshot("cpu", node_partitions=["cpu"], capacity=Capacity(nodes_total=10, nodes_idle=3))
    assert terminal.overview_row(server)[6] == "3 of 10 nodes idle"
    assert terminal.overview_row(server, bars=terminal.BAR_WIDTH)[6] == "██░░░░░░ 3 of 10 nodes idle"
    assert terminal.overview_row(server, compact=True)[6] == "3/10 nodes idle"
    server.capacity.nodes_idle = None
    assert terminal.overview_row(server, bars=terminal.BAR_WIDTH)[6] == "? of 10 nodes idle"


def test_a_bar_adds_to_a_cell_and_takes_nothing_but_the_word_free_out_of_it(fleet):
    """Every number the overview printed before it had bars is still printed, in the same words."""
    for server in fleet.servers:
        plain = terminal.overview_row(server)
        barred = terminal.overview_row(server, bars=terminal.BAR_WIDTH)
        assert barred[:6] == plain[:6] and barred[8] == plain[8]
        for before, after in zip(plain[6:8], barred[6:8], strict=True):
            text = after.lstrip("█░ ")
            assert text in (before, before.removesuffix(" free")), (server.name, before, after)
            assert after == text or len(after) - len(text) == terminal.BAR_WIDTH + 1
    by_name = {s.name: terminal.overview_row(s, bars=terminal.BAR_WIDTH)[6:8] for s in fleet.servers}
    assert by_name["vale"] == ["███░░░░░ 9 of 28 GPUs", "██░░░░░░ fairshare 0.250 (default of 2)"]
    assert by_name["elm"] == ["███████░ 76G of 80G", "████░░░░ disk 518G free"]
    assert by_name["deucalion"] == ["n/a", "███████░ 3.1k node-h (default 1.4k)"]
    assert by_name["meluxina"] == ["n/a", "█████░░░ 185 node-h (default 80)"]


def test_a_bar_takes_the_color_its_quantity_has_elsewhere(fleet):
    vale = next(s for s in fleet.servers if s.name == "vale")
    ui.set_color_mode("always")
    capacity, budget = terminal.overview_row(vale, bars=terminal.BAR_WIDTH)[6:8]
    capacity_style = terminal._CAPACITY_STYLE[vale.capacity.severity]
    assert capacity == f"{ui.gauge(9 / 28, *capacity_style)} {ui.c('9 of 28 GPUs', *capacity_style)}"
    assert budget == f"{ui.gauge(0.25, *terminal._fairshare_style(vale.budgets[0]))} {terminal.budget_cell(vale)}"


def test_the_overview_gives_up_the_grant_parenthetical_then_its_bars_and_never_wraps_for_them(fleet):
    # An end date adds the ENDS column, so the table is wider than 100 columns at every step below.
    grant = next(s for s in fleet.servers if s.name == "deucalion").budgets[0]
    grant.ends, grant.days_left = date(2099, 1, 1), (date(2099, 1, 1) - TODAY).days

    def table_at(width):
        """The width of the fleet table rendered for ``width`` columns, and the cells of vale's row."""
        lines = terminal.render_overview(fleet, width=width).splitlines()
        assert max(map(ui.display_width, lines)) <= width
        rows = lines[next(i for i, line in enumerate(lines) if line.startswith("SERVER")) : -1]
        return max(map(len, rows)), " ".join(next(row for row in rows if row.startswith("vale")).split())

    full, row = table_at(200)
    assert row.endswith("slot~22m ███░░░░░ 9 of 28 GPUs ██░░░░░░ fairshare 0.250 (default of 2) -")
    no_parenthetical, row = table_at(full - 1)  # one column short: the parenthetical goes, the bars stay
    assert row.endswith("slot~22m ███░░░░░ 9 of 28 GPUs ██░░░░░░ fairshare 0.250 -")
    narrow, row = table_at(no_parenthetical - 1)  # then both bars lose three cells
    assert row.endswith("slot~22m ██░░░ 9 of 28 GPUs █░░░░ fairshare 0.250 -")
    assert narrow == no_parenthetical - 2 * (terminal.BAR_WIDTH - terminal.BAR_NARROW)
    plain, row = table_at(narrow - 1)  # then the bars go, and the table is the one from before it had them
    assert row.endswith("slot~22m 9 of 28 GPUs free fairshare 0.250 -")
    assert plain < narrow and narrow - 1 >= 100  # still the wide layout (NEXT is in the row), not the 80-column one
    _width, row = table_at(80)  # the 80-column layout never had room for them
    assert row.endswith("5 1 9/28 GPUs free fairshare 0.250")
    assert "█" not in terminal.render_overview(fleet, width=80)


def test_a_server_marked_out_of_service_shows_no_end_date(fake_fleet):
    """A server marked out of service shows ``-`` under ENDS and in ``hpc budget``, although its grant has a date."""
    retired = config.parse_cluster(
        {
            "name": "retired",
            "ssh": "retired",
            "status": "disabled",
            "status_note": "grant spent",
            "allocations": {"g": {"account": "g", "units": "gpu-h", "limit": 2400, "ends": "2027-04-30"}},
        },
        stem="retired",
    )
    snap = collect.collect([retired], today=TODAY)
    server = snap.servers[0]
    assert [b.ends for b in server.budgets] == [date(2027, 4, 30)]  # the date is still in the data
    assert str(terminal.ends_cell(server)) == "-"
    assert "2027-04-30" not in terminal.render_overview(snap) and "2027-04-30" not in terminal.render_budget(snap)


def test_the_ends_cell_is_the_next_live_deadline_and_the_column_hides_when_empty(fleet):
    over = _quota(1.0, ends=date(2026, 7, 1), state="expired")
    soon, later = _quota(1.0, ends=date(2026, 9, 1)), _quota(1.0, ends=date(2027, 4, 30))
    assert str(terminal.ends_cell(ServerSnapshot("x", budgets=[over, later, soon]))).startswith("2026-09-01")
    assert str(terminal.ends_cell(ServerSnapshot("x", budgets=[over]))) == "-"
    assert "ENDS" not in terminal.render_overview(fleet)  # no grant in this fleet declares an end date
    fleet.servers[0].budgets[0].ends = date(2027, 4, 30)
    assert "ENDS" in terminal.render_overview(fleet)


def test_runs_out_shows_the_date_and_rate_marks_an_early_one_and_shortens_before_the_table_wraps(fleet):
    today, now = date(2026, 8, 5), datetime(2026, 8, 5, 12, tzinfo=timezone.utc)
    spent = _quota(1292.0, ends=date(2027, 4, 30))
    spent.burn_per_day, spent.runs_out = 14.0, date(2026, 8, 27)
    assert str(terminal.budget_runs_out(spent, today)) == "2026-08-27 (22d) at 14 node-h/d ⚠"  # empty before the grant ends
    spent.ends = date(2026, 8, 20)
    assert str(terminal.budget_runs_out(spent, today)) == "2026-08-27 (22d) at 14 node-h/d"
    assert str(terminal.budget_runs_out(spent, today, rate=False, day=False)) == "22d"
    assert str(terminal.budget_runs_out(_quota(1.0), today)) == ""  # no rate: under a day of history
    assert "RUNS OUT" not in terminal.render_budget(fleet, now=now)

    fleet.servers[0].budgets[0].burn_per_day, fleet.servers[0].budgets[0].runs_out = 14.0, date(2026, 11, 3)
    fleet.servers[0].budgets[0].probed_at = now  # read on the test's day, not the real one: no ⚠
    rows = {width: terminal.render_budget(fleet, now=now, width=width).splitlines() for width in (160, 120, 80)}
    assert all(ui.display_width(line) <= width for width, lines in rows.items() for line in lines)
    assert rows[160][0].endswith("USAGE                                        RUNS OUT")
    assert rows[160][1].endswith("2026-11-03 (90d) at 14 node-h/d") and rows[160][2].endswith("90/1.8k node-h")
    assert rows[120][1].endswith("360/1.8k node-h            2026-11-03 (90d)")  # the rate goes first
    assert rows[80][1].endswith("1.4k node-h (80%)          2026-11-03 (90d)")
    assert len(rows[160]) == len(rows[120]) == len(rows[80])  # and no cell wrapped


# --------------------------------------------------------------------------- alerts
def test_alerts_print_most_serious_first_and_notes_only_with_detail(fleet):
    vale, elm, oak = fleet.servers[2:]
    vale.alerts = [Alert("jobs_no_estimate", Severity.INFO, "vale: 1 pending job(s) with no start estimate yet")]
    elm.alerts = [Alert("disabled", Severity.INFO, "elm: a note")]
    oak.alerts = [Alert("disk_high", Severity.WARN, "oak: disk 95% full")]
    vale.alerts.append(Alert("grant_ended", Severity.CRIT, "vale: grant acct2 has ENDED"))
    block = terminal.render_overview(fleet).split("\n\n")[1].splitlines()
    assert block == ["  ✗  vale: grant acct2 has ENDED", "  ⚠  oak: disk 95% full", "  … and 2 notes (-d)"]
    detail = terminal.render_overview(fleet, detail=True).split("\n\n")[1].splitlines()
    assert detail[:2] == block[:2]
    assert [line.split(":")[0] for line in detail[2:]] == ["  ·  vale", "  ·  elm"]


def test_alerts_are_colored_by_severity(fleet):
    ui.set_color_mode("always")
    fleet.servers[0].alerts = [Alert("grant_ended", Severity.CRIT, "deucalion: ended")]
    fleet.servers[2].alerts = [Alert("jobs_no_estimate", Severity.INFO, "vale: 1 pending job(s) with no start estimate yet")]
    text = terminal.render_overview(fleet, detail=True)
    assert "\033[31m  ✗  \033[0m\033[31mdeucalion: ended\033[0m" in text
    assert "\033[2m  ·  \033[0m\033[2mvale: 1 pending job(s)" in text


# --------------------------------------------------------------------------- age
def _aged(server, now, *, age_s, error=None):
    """Every section of ``server`` last read ``age_s`` ago; ``error`` is the jobs section's latest attempt."""
    then = now - timedelta(seconds=age_s)
    server.section_status = {name: SectionStatus(last_attempt_at=then, last_success_at=then) for name in server.section_status}
    if error:
        server.section_status["jobs"] = SectionStatus(last_attempt_at=now, last_success_at=then, error=error)


@pytest.mark.parametrize(
    ("age_s", "error", "cell", "total"),
    [
        (5, None, "vale online now 5 1", "across 5 server(s)"),  # current
        (12 * 60, None, "vale online 12m 5 1", "across 5 server(s) · oldest data 12m"),  # stale: old, and nothing wrong
        (14 * 60, "queue timed out", "vale online 14m ! 5 1", "across 5 server(s) · oldest data 14m"),  # the refresh failed
    ],
)
def test_the_age_column_in_each_freshness_state(fleet, age_s, error, cell, total):
    now = datetime.now(timezone.utc)
    _aged(fleet.servers[2], now, age_s=age_s, error=error)
    text = terminal.render_overview(fleet, now=now)
    row = next(line for line in text.splitlines() if line.startswith("vale "))
    assert " ".join(row.split()).startswith(cell)  # the counts as they are, with no star and no relabel
    assert "*" not in text and "partial" not in text
    assert text.splitlines()[-1].endswith(total)
    # Only the failed refresh is something to act on: it gets one line naming the server and the error.
    assert ("vale: jobs refresh failed, showing data from 14m ago — queue timed out" in text) is bool(error)


def test_a_cached_fleet_shows_ages_and_keeps_its_totals(fleet, golden):
    now = datetime.now(timezone.utc)
    for s in fleet.servers:
        _aged(s, now, age_s=45 * 60)
    _aged(fleet.servers[2], now, age_s=10)  # vale was just refreshed
    text = terminal.render_overview(fleet, now=now, detail=True)
    assert "old)" not in text and "deucalion · jobs: 45m old" in text and "vale · jobs: current" in text
    golden("overview_stale.txt", text)


def test_the_cached_header_gives_the_age_of_the_oldest_data_and_when_a_server_was_last_asked(fleet):
    now = datetime.now(timezone.utc)
    for s in fleet.servers:
        _aged(s, now, age_s=3 * 3600)
    assert terminal.cached_header(fleet, 3 * 3600, now) == "cached · 3h old · 5 server(s)"
    _aged(fleet.servers[0], now, age_s=45 * 60)
    assert terminal.cached_header(fleet, 45 * 60, now) == "cached · between 45m and 3h old · 5 server(s)"
    _aged(fleet.servers[0], now, age_s=3 * 3600, error="Permission denied")  # asked a second ago; the row says "3h !"
    assert terminal.cached_header(fleet, 1, now) == "cached · 3h old · last asked just now · 5 server(s)"


def test_legacy_rows_without_section_ages_are_counted_and_said_to_be_of_unknown_age(fleet):
    fleet.servers[0].section_status = None
    text = terminal.render_overview(fleet)
    row = next(line for line in text.splitlines() if line.startswith("deucalion"))
    assert " ".join(row.split()).startswith("deucalion online ? 14 4")
    assert text.splitlines()[-1].endswith("across 5 server(s) · 1 of unknown age")


def test_a_fresh_snapshot_has_no_age_suffix(fleet):
    assert "old" not in terminal.render_overview(fleet, detail=True)


# --------------------------------------------------------------------------- formatting helpers
@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(None, "-"), (0, "-"), (45, "45s"), (11 * 60, "11m"), (4271, "1h11m"), (119700, "1d9h")],
)
def test_elapsed_keeps_days(seconds, expected):
    assert terminal.dur_short(seconds) == expected


@pytest.mark.parametrize(("seconds", "expected"), [(3300, "55m"), (138840, "38h34m"), (4620, "1h17m")])
def test_a_wait_is_counted_in_hours_never_days(seconds, expected):
    """ "38h34m" compares directly against a time limit; "1d14h" makes you do arithmetic."""
    assert terminal.eta_short(seconds) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(984 * 1024**3, "984G"), (1.5 * 1024**4, "1.5T"), (61 * 1024**3, "61G"), (512 * 1024**2, "512M")],
)
def test_disk_numbers_read_the_way_df_printed_them(value, expected):
    assert ui.bytes_h(value) == expected


def test_the_table_ignores_ansi_when_it_measures_a_column():
    """A colored cell is 9 bytes wider than it looks; measuring bytes would shift the column."""
    ui.set_color_mode("always")
    lines = ui.table(["STATE", "V"], [[ui.c("RUNNING", "green"), "x"], ["PENDING", "y"]]).splitlines()
    assert [ui.display_width(ln) for ln in lines] == [10, 10, 10]
    assert lines[1].endswith("\033[0m  x")
    assert len(lines[1]) == len(lines[2]) + len("\033[32m\033[0m")


def test_the_table_wraps_long_cells_inside_the_requested_terminal_width():
    text = ui.table(
        ["SERVER", "NAME / REASON"],
        [["cluster", "a deliberately long pending reason that must remain readable in a narrow terminal"]],
        width=40,
    )
    assert max(ui.display_width(line) for line in text.splitlines()) <= 40
    assert "readable" in text


def test_long_failure_details_fit_the_terminal(fleet):
    server = fleet.servers[0]
    server.section_status["jobs"].error = "A long diagnostic with an identifier " + "x" * 100
    for render in (terminal.render_jobs, lambda snapshot, **kw: terminal.render_overview(snapshot, detail=True, **kw)):
        text = render(fleet, width=80)
        assert max(ui.display_width(line) for line in text.splitlines()) <= 80


def test_wrapping_keeps_words_and_colors_together():
    ui.set_color_mode("always")
    source = ui.c("remaining compute", "green") + " " + ui.c("across grants", "yellow")
    wrapped = ui._split_visible(source, 18)
    assert [ui.display_width(line) for line in wrapped] == [17, 13]
    assert "compute" in wrapped[0] and "grants" in wrapped[1]
    assert all(line.endswith("\033[0m") for line in wrapped)


def test_widths_are_counted_in_terminal_cells():
    assert ui.display_width("学習ジョブ") == 10 and ui.display_width("ｇｐｕ") == 6
    assert ui.display_width("e\u0301") == 1  # a combining accent takes no cell of its own
    assert ui.display_width("\033[1;31mabc\033[0m") == 3
    assert ui.display_width("\033[2Jjob") == 7  # not a color: counted, and the text after it is never skipped
    lines = ui.table(["NAME", "N"], [["学習", "1"], ["ab", "2"]]).splitlines()
    assert [ui.display_width(line) for line in lines] == [7, 7, 7]


def test_wide_characters_never_push_a_line_past_the_width(fleet):
    fleet.servers[0].name = "計算機クラスタ"
    fleet.servers[2].jobs[0].name = "学習ジョブ🚀é" * 3
    for width in (60, 80, 120):
        for text in (terminal.render_overview(fleet, detail=True, width=width), terminal.render_jobs(fleet, width=width)):
            assert max(map(ui.display_width, text.splitlines())) <= width
            assert "学習ジョブ" in text


def test_ellipsize_counts_cells_keeps_an_escape_sequence_whole_and_resets_a_color_it_cuts():
    assert ui.ellipsize("Total 812 of 1000 core-h used", 22) == "Total 812 of 1000…"
    assert ui.display_width(ui.ellipsize("学習ジョブ" * 4, 9)) <= 9
    assert ui.ellipsize("\033[1;31mTotal 812 of 1000 core-h used\033[0m", 22) == "\033[1;31mTotal 812 of 1000…\033[0m"
    assert ui.ellipsize("ab\033[31mcdefgh", 4) == "ab\033[31mc…\033[0m"


def test_free_text_is_cut_with_an_ellipsis_at_a_named_width():
    error = "ssh: connect to host login.example.org port 22: Connection timed out after many retries"
    down, server = ServerSnapshot("down", reachable=False, error=error), ServerSnapshot("x", reachable=True)
    failed, raw = Budget(BudgetKind.ERROR, note=error), Budget(BudgetKind.RAW, raw=error)
    long = [terminal.note_cell(down), terminal.budget_usage(failed, server), terminal.budget_usage(raw, server)]
    short = [str(terminal.budget_short(failed, server)), str(terminal.budget_short(raw, server))]
    assert all(cell.endswith("…") and ui.display_width(cell) <= terminal.TEXT_LONG for cell in long)
    assert all(cell.endswith("…") and ui.display_width(cell) <= terminal.TEXT_SHORT for cell in short)
    assert terminal.render_nodes(FleetSnapshot(servers=[down])) == f"● down: {ui.ellipsize(error, terminal.TEXT_LONG)}"


def test_width_is_deterministic_when_output_is_redirected(monkeypatch):
    monkeypatch.setattr(terminal.sys.stdout, "isatty", lambda: False, raising=False)
    assert terminal.terminal_width() == 120


# --------------------------------------------------------------------------- color precedence
def test_color_mode_precedence(monkeypatch):
    monkeypatch.setattr(ui.sys.stdout, "isatty", lambda: False, raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)

    ui.set_color_mode("auto")
    assert ui.use_color() is False  # piped, nothing forcing it
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert ui.use_color() is True  # FORCE_COLOR beats a pipe
    monkeypatch.setenv("NO_COLOR", "1")
    assert ui.use_color() is True  # ... and beats NO_COLOR
    monkeypatch.delenv("FORCE_COLOR")
    assert ui.use_color() is False  # NO_COLOR alone wins over a pipe

    ui.set_color_mode("always")
    assert ui.use_color() is True  # an explicit flag beats every environment variable
    ui.set_color_mode("never")
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert ui.use_color() is False


def test_nothing_below_render_ever_emits_an_escape(fleet):
    """The model invariant, checked from the other side: with color off the views are plain text."""
    for text in (
        terminal.render_overview(fleet, detail=True),
        terminal.render_jobs(fleet),
        terminal.render_budget(fleet),
        terminal.render_gpus(fleet),
        terminal.render_nodes(fleet),
    ):
        assert "\033" not in text


def test_the_renderer_needs_nothing_but_the_snapshot(fleet, monkeypatch):
    """No config re-read, no ssh: the network guard is armed and load_clusters would be a bug."""
    monkeypatch.setattr(config, "load_clusters", lambda *a, **k: pytest.fail("renderer re-read the config"))
    terminal.render_overview(fleet, detail=True)
    terminal.render_budget(fleet)


def test_a_box_and_a_cluster_take_different_table_shapes(fleet):
    blocks = {s.name: terminal.job_block(s) for s in fleet.servers}
    assert "JOBID" in blocks["vale"] and "STARTS" in blocks["vale"]
    assert "PID" not in blocks["vale"]
    assert blocks["oak"] == ""  # nothing of the user's and nobody else's either
    assert "others:" in blocks["elm"]


def test_the_more_line_names_what_lists_every_job_in_the_view_it_is_printed_in(fleet):
    """The overview takes no ``--all``: its line names the ``hpc jobs`` command; ``hpc jobs`` names its own flag."""
    assert "  … and 8 more (hpc jobs deucalion --all)" in terminal.render_overview(fleet, detail=True).splitlines()
    assert "  … and 8 more (--all)" in terminal.render_jobs(fleet).splitlines()
    assert "more (" not in terminal.render_jobs(fleet, limit=None)


def test_a_node_that_takes_no_jobs_shows_its_state_where_the_free_count_would_be():
    nodes = [
        NodeRow("a", state="drained", gpus_total=8, gpus_used=0, severity=Severity.WARN),
        NodeRow("b", state="mixed", gpus_total=8, gpus_used=8, severity=Severity.WARN),
        NodeRow("c", state="mixed", gpus_total=3, gpus_used=2, severity=Severity.INFO),
    ]
    assert [row[5] for row in terminal.node_rows(ServerSnapshot("x", nodes=nodes))] == ["drained", "full", "1 free"]


def test_kinds_are_labeled_the_way_the_fleet_table_labels_them(fleet):
    assert [s.kind is Kind.BOX for s in fleet.servers] == [False, False, False, True, True]
