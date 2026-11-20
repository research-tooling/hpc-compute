"""The HTML page: escaping, severity classes, self-containment, well-formedness.

Not a golden-file test. The terminal view is frozen byte for byte because the look of the whole
screen is what it must keep; a web page's requirement is different and narrower — it must contain
the same data, must survive hostile input from a remote machine, and must render with no network.
Those are properties, so they are asserted as properties.
"""

import os
from datetime import date, datetime, timedelta
from html import escape
from html.parser import HTMLParser
from pathlib import Path

import pytest
from conftest import FakeFleet
from test_render_terminal import ROUTES

from compute import cache, collect, config
from compute.model import Alert, Capacity, FleetSnapshot, SectionStatus, ServerSnapshot, Severity
from compute.probes import ssh
from compute.render import html, terminal, ui

TODAY = date(2026, 8, 5)
NOW = datetime(2026, 8, 5, 12, 0, 0)

#: Void elements never close, so a "balanced tags" check has to know them.
VOID = {"meta", "br", "hr", "img", "link", "input"}


class _Balance(HTMLParser):
    """Parses the page and records the tag stack — the cheap "is this well-formed" check."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.problems: list[str] = []
        self.tags: list[str] = []
        self.text: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        if tag not in VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if not self.stack or self.stack[-1] != tag:
            self.problems.append(f"</{tag}> closes {self.stack[-1:] or ['nothing']}")
            return
        self.stack.pop()

    def handle_data(self, data):
        self.text.append(data)


def parse(page: str) -> _Balance:
    p = _Balance()
    p.feed(page)
    p.close()
    assert not p.problems, p.problems
    assert not p.stack, f"unclosed: {p.stack}"
    return p


@pytest.fixture(autouse=True)
def plain_color():
    ui.set_color_mode("never")
    yield
    ui.set_color_mode("auto")


@pytest.fixture
def fleet(monkeypatch, probe_text, fixture_dir):
    monkeypatch.setattr(ssh, "run", FakeFleet(probe_text, ROUTES).run)
    clusters = {c.name: c for c in config.load_clusters(fixture_dir)}
    order = ["deucalion", "meluxina", "vale", "elm", "oak"]
    return collect.collect([clusters[n] for n in order], today=TODAY)


@pytest.fixture
def page(fleet):
    return html.render(fleet, now=NOW, host="testhost")


# --------------------------------------------------------------------------- structure
def test_the_page_parses_and_its_tags_are_balanced(page):
    parsed = parse(page)
    assert parsed.tags.count("table") >= 3  # overview + at least one job block + one node table
    assert "thead" in parsed.tags and "tbody" in parsed.tags


def test_the_page_carries_the_refresh_and_a_title(page):
    assert '<meta http-equiv="refresh" content="300">' in page
    assert "<title>HPC fleet — testhost</title>" in page


def test_every_severity_becomes_a_css_class(page):
    for sev in Severity:
        assert f".sev-{sev.value}" in page, f"no rule for {sev}"
    # ... and the classes are actually used, not just declared.
    assert 'class="sev-' in page.split("</style>")[1]


def test_nothing_is_loaded_from_the_network(page):
    """A page that fetches anything is a page that breaks on a laptop with no network."""
    for token in ("http://", "https://", "//cdn", "<script", "<link", "<img", "url(", "@import"):
        assert token not in page.lower(), f"page references {token}"


def test_no_ansi_escape_survives_into_the_page(fleet):
    """`hpc html` may run from a TTY, where color is on: the renderer must force it off."""
    ui.set_color_mode("always")
    page = html.render(fleet, now=NOW, host="testhost")
    assert "\033" not in page
    assert ui.color_mode() == "always"  # ... and the caller's mode is restored


# --------------------------------------------------------------------------- escaping
def test_a_job_name_containing_markup_is_escaped(fleet):
    """Job names and usernames come off other people's machines; treat every one as hostile."""
    vale = next(s for s in fleet.servers if s.name == "vale")
    vale.jobs[0].name = "<script>alert('x')</script>"
    vale.jobs[0].user = "<b>evil</b>"
    vale.nodes[0].users = ["<i>nobody</i>"]

    page = html.render(fleet, now=NOW, host="testhost")
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
    assert "<b>evil</b>" not in page and "<i>nobody</i>" not in page
    parsed = parse(page)
    assert "script" not in parsed.tags
    # The text is still there — escaped, not dropped: an injected name must stay readable.
    assert any("alert('x')" in t for t in parsed.text)


def test_a_hostile_alert_message_is_escaped(fleet):
    fleet.servers[2].alerts.append(Alert("disk_high", Severity.WARN, "vale: <img src=x onerror=1>"))
    page = html.render(fleet, now=NOW, host="testhost")
    assert "<img" not in page
    assert "&lt;img" in page


# --------------------------------------------------------------------------- content parity
def test_the_page_shows_every_server_and_the_detail_tables(page):
    for name in ("deucalion", "meluxina", "vale", "elm", "oak"):
        assert name in page
    assert "JOBID" in page and "NAME / REASON" in page  # per-job block
    assert "NODE" in page and "GPUS" in page  # per-node table (the -d level of detail)
    assert "FREE CAPACITY" in page and "REMAINING" in page and "ENDS" in page
    assert '<th class="num">AGE</th>' in page  # the fleet table
    assert "<th>UTIL</th>" in page and "<td>util  85%</td>" in page  # a box's card table
    assert "<th>GRANT</th>" in page and "<td>total (across grants)</td>" in page  # the per-grant budget table


def test_the_alert_lines_are_the_collectors_alerts(fleet, page):
    for alert in (a for s in fleet.servers for a in s.alerts):
        assert escape(alert.message) in page


def test_a_stale_page_says_so(fleet):
    assert "showing the previous snapshot" in html.render(fleet, now=NOW, stale=True, host="h")
    assert "showing the previous snapshot" not in html.render(fleet, now=NOW, host="h")


def test_a_page_rendered_from_the_cache_says_so_gives_the_datas_age_and_names_its_publisher(fleet):
    then = NOW - timedelta(minutes=45)
    for s in fleet.servers:
        s.section_status = {name: SectionStatus(last_attempt_at=then, last_success_at=then) for name in s.section_status}
    cached = html.render(fleet, now=NOW, host="h", reused=html.CACHED)
    assert "rendered from the cache (--cached): no server was asked. The data is 45m old." in cached
    assert "unreachable" not in cached and cached.count('<td class="num">45m</td>') == 5  # every row carries its age
    held = html.render(fleet, now=NOW, host="h", publisher="hpc serve --refresh", reused=html.HELD)
    assert "no server was due for a probe on this run — rendered from the cache. The data is 45m old." in held
    assert "published by hpc serve --refresh" in held.split("</div>")[0] and "compute-snapshot.timer" not in held
    assert "from the cache" not in html.render(fleet, now=NOW, host="h")
    assert "The data is 45m old." in html.render_text(fleet, now=NOW, host="h", reused=html.HELD).splitlines()[2]


def test_the_budget_table_has_runs_out_and_alerts_are_listed_most_serious_first(fleet):
    budget = fleet.servers[0].budgets[0]
    budget.burn_per_day, budget.runs_out = 14.0, date(2026, 11, 3)
    budget.probed_at = NOW  # read on the test's day, not the real one: runs out 90 days later, no ⚠
    fleet.servers[4].alerts = [Alert("disk_high", Severity.WARN, "oak: disk 95% full")]
    fleet.servers[2].alerts = [Alert("disabled", Severity.INFO, "vale: a note")]
    fleet.servers[3].alerts = [Alert("grant_ended", Severity.CRIT, "elm: ended")]
    page = html.render(fleet, now=NOW, host="h")
    assert "<th>RUNS OUT</th>" in page and "<td>2026-11-03 (90d) at 14 node-h/d</td>" in page
    items = [line for line in page.splitlines() if line.startswith("<li")]
    assert [item.split(">")[1].split("<")[0] for item in items] == ["✗  elm: ended", "⚠  oak: disk 95% full", "·  vale: a note"]


def test_the_header_carries_the_generation_time_and_the_age_of_the_oldest_data(fleet):
    for s in fleet.servers:
        then = NOW - timedelta(minutes=7)
        s.section_status = {name: SectionStatus(last_attempt_at=then, last_success_at=then) for name in s.section_status}
    fleet.servers[0].section_status["jobs"] = SectionStatus(NOW, NOW - timedelta(hours=3), "x")
    page = html.render(fleet, now=NOW, host="testhost")
    head = page.split("</div>")[0]
    assert "2026-08-05T12:00:00" in head
    assert head.endswith(" · data between 7m and 3h old")  # the AGE cells say 7m and 3h !


# --------------------------------------------------------------------------- the text sibling
def test_the_text_sibling_is_the_no_color_terminal_render(fleet):
    text = html.render_text(fleet, now=NOW, host="testhost")
    assert "\033" not in text
    assert terminal.render_overview(fleet, detail=True, now=NOW) in text
    assert "testhost" in text.splitlines()[0]


def test_the_text_sibling_has_the_same_layout_whatever_terminal_writes_it(fleet, monkeypatch):
    written_by_the_timer = html.render_text(fleet, now=NOW, host="testhost")  # no terminal at all
    monkeypatch.setattr(terminal.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(terminal.shutil, "get_terminal_size", lambda fallback=(120, 24): os.terminal_size((80, 24)))
    assert html.render_text(fleet, now=NOW, host="testhost") == written_by_the_timer
    assert terminal.render_overview(fleet, detail=True, now=NOW, width=html.TEXT_WIDTH) in written_by_the_timer


def test_a_job_block_is_headed_by_its_section_as_in_the_terminal(fleet):
    by_name = {s.name: s for s in fleet.servers}
    assert html.job_section(by_name["elm"], NOW).startswith('<h2>elm <span class="meta">gpus · ')  # a box's processes
    assert '<p class="foot">── none of yours · ' in html.job_section(by_name["elm"], NOW)  # the terminal's summary line
    assert html.job_section(by_name["vale"], NOW).startswith('<h2>vale <span class="meta">jobs · ')


# --------------------------------------------------------------------------- writing
def test_write_publishes_both_files_and_replaces_them_atomically(fleet, tmp_path):
    target = tmp_path / "out" / "status.html"
    page_path, txt_path = html.write(fleet, target, now=NOW, host="testhost")
    assert page_path == target and txt_path == tmp_path / "out" / "status.txt"
    assert page_path.read_text().startswith("<!DOCTYPE html>")
    assert txt_path.read_text().startswith("2026-08-05T12:00:00")
    assert not list(target.parent.glob("*.tmp"))  # no temporary left behind

    html.write(fleet, target, now=NOW, host="testhost")  # rewriting is an overwrite, never a failure
    assert len(list(target.parent.iterdir())) == 2


def test_the_default_path_follows_xdg_data_home(monkeypatch, tmp_path):
    monkeypatch.setenv(html.DATA_ENV, str(tmp_path))
    assert html.default_path() == tmp_path / "compute" / "status.html"
    monkeypatch.delenv(html.DATA_ENV)
    assert html.default_path().is_relative_to(Path.home() / ".local" / "share")


# --------------------------------------------------------------------------- the offline guard
def test_an_all_unreachable_run_publishes_the_previous_snapshot(fleet, tmp_path, monkeypatch, probe_text):
    """The whole point of the guard: a laptop off the VPN must not overwrite the last good picture."""
    monkeypatch.setenv(cache.STATE_ENV, str(tmp_path / "state"))
    cache.store(fleet)

    dead = [config.parse_cluster({"name": s.name, "ssh": s.name}, stem=s.name) for s in fleet.servers]
    monkeypatch.setattr(ssh, "run", FakeFleet(probe_text, {}).run)  # every alias refuses
    offline = collect.collect(dead, today=TODAY)
    assert cache.reachable_count(offline) == 0
    assert cache.store(offline) is False  # the guard refused to overwrite the good file

    kept = cache.load_cache()
    assert cache.reachable_count(kept) >= 1
    page = html.render(kept, now=NOW, stale=True, host="testhost")
    assert "showing the previous snapshot" in page
    assert "9 of 28 GPUs free" in page  # the real numbers, not a wall of errors


def test_retained_job_counts_carry_their_age_and_the_total_says_how_old_the_oldest_is():
    old = ServerSnapshot(
        "offline",
        reachable=False,
        error="connection timed out",
        capacity=Capacity(jobs_running=7, jobs_pending=2),
        section_status={"jobs": SectionStatus(NOW, NOW - timedelta(minutes=10), "connection timed out")},
    )
    live = ServerSnapshot(
        "online",
        reachable=True,
        capacity=Capacity(jobs_running=3, jobs_pending=0),
        section_status={"jobs": SectionStatus(NOW, NOW, None)},
    )
    page = html.render(FleetSnapshot(servers=[old, live]), now=NOW, host="testhost")
    assert '<td>offline</td><td>unreachable</td><td class="num">10m</td><td class="num">7</td>' in page
    assert "(cached)" not in page
    assert "10 running · 2 pending across 2 server(s) · oldest data 10m" in page
    parse(page)
