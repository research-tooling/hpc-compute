"""Budget probe tests: the account-keyed contract, the join rules, and the df variants."""

import math

import pytest

from compute import config
from compute.model import Budget, BudgetKind, Severity
from compute.probes import budget, ssh


def _cluster(**data):
    return config.parse_cluster(data, stem=data.get("name", "test"))


def _fake_run(text: str, rc: int = 0):
    """An ``ssh.run`` that serves fixture text and records what it was asked to execute."""
    calls: list[tuple[str | None, str]] = []

    def run(alias, command, *, timeout=25.0):
        calls.append((alias, command))
        return ssh.ProbeResult(rc=rc, stdout=text if rc == 0 else "", stderr="" if rc == 0 else text)

    run.calls = calls  # type: ignore[attr-defined]
    return run


def _probe(cfg):
    """One server's budgets the way the collector gets them: plan, run the plan's command, interpret."""
    plan = budget.plan(cfg)
    if plan.command is None:
        return plan.budgets
    return budget.interpret(plan, ssh.run(config.ssh_alias(cfg), plan.command))


# --------------------------------------------------------------------------- pure parsing
def test_parse_account_lines_reads_per_line_not_merged():
    """A whole-text parse_kv would merge every row into one dict and keep only the last account —
    the reason account rows are parsed line by line."""
    rows, star = budget.parse_account_lines(
        "some banner text\naccount=p1 used=60 limit=140 unit=node-h\naccount=p2 used=35 limit=140 unit=node-h\n"
    )
    assert [r["account"] for r in rows] == ["p1", "p2"]
    assert rows[0]["used"] == "60" and rows[1]["used"] == "35"
    assert star is None


def test_parse_account_lines_lifts_the_star_sentinel_out():
    rows, star = budget.parse_account_lines("account=a1 used=5 unit=gpu-core-h\naccount=* used=0 unit=gpu-core-h\n")
    assert [r["account"] for r in rows] == ["a1"]
    assert star is not None and star["used"] == "0"
    assert budget.parse_account_lines("") == ([], None)
    assert budget.parse_account_lines("no pairs here\nused=1 limit=2\n") == ([], None)  # un-keyed lines are not rows


def test_parse_kv_ignores_everything_that_is_not_a_pair():
    assert budget.parse_kv("account=p1 used=60 limit=140 unit=node-h") == {
        "account": "p1",
        "used": "60",
        "limit": "140",
        "unit": "node-h",
    }
    assert budget.parse_kv("some banner text\nused=1 limit=2\n") == {"used": "1", "limit": "2"}
    assert budget.parse_kv("") == {}


def test_parse_size():
    assert budget.parse_size("984G") == 984 * 1024**3
    assert budget.parse_size("1.8T") == pytest.approx(1.8 * 1024**4)
    assert budget.parse_size("926Gi") == 926 * 1024**3
    assert budget.parse_size("0") == 0
    assert budget.parse_size("") is None
    assert budget.parse_size("-") is None


def test_parse_df_anchors_on_the_first_percentage(probe_text):
    linux = budget.parse_df(probe_text("disk/elm_df.txt"))
    assert linux is not None
    assert linux.frac == 0.46
    assert linux.size == 984 * 1024**3
    assert linux.avail == 518 * 1024**3

    # macOS adds iused/ifree/%iused, so counting columns from the right lands on the wrong number —
    # and the SECOND percentage (0%) would report an empty disk.
    mac = budget.parse_df(probe_text("disk/synth_macos_df.txt"))
    assert mac is not None and mac.frac == 0.46
    assert mac.size == 926 * 1024**3

    full = budget.parse_df(probe_text("disk/synth_full_df.txt"))
    assert full is not None and full.frac == 0.97
    assert budget.parse_df("") is None
    assert budget.parse_df("df: /nope: No such file or directory") is None


def test_parse_df_picks_the_data_line_by_its_shape_not_its_position(probe_text):
    banner = "Welcome to the login node. Quota: 51% used\nFilesystem      Size  Used Avail Use% Mounted on\n"
    d = budget.parse_df(banner + probe_text("disk/elm_df.txt"))
    assert d is not None and (d.frac, d.size) == (0.46, 984 * 1024**3)
    assert budget.parse_df(banner) is None
    unknown = budget.parse_df("autofs  -  -  -  0% /home")  # df's "-" for a size it does not know
    assert unknown is not None and (unknown.frac, unknown.size) == (0.0, None)


def test_parse_raw_line_squeezes_box_drawing(probe_text):
    line = budget.parse_raw_line(probe_text("budget/deucalion_cmd.txt"))
    assert "acct1" in line and "360" in line and "1800" in line
    assert "│" not in line
    assert budget.parse_raw_line("no numbers here\n") == ""


# --------------------------------------------------------------------------- the join
def test_one_call_serves_every_grant(probe_text, fixture_dir, monkeypatch):
    """N grants, one probe call (site tools are rate-limited), and the
    probe runs verbatim — no substitution."""
    run = _fake_run(probe_text("budget/meluxina_probe.txt"))
    monkeypatch.setattr(ssh, "run", run)
    cfg = next(c for c in config.load_clusters(fixture_dir) if c.name == "meluxina")

    bs = _probe(cfg)
    assert [(b.account, b.kind) for b in bs] == [("p1", BudgetKind.QUOTA), ("p2", BudgetKind.QUOTA)]
    assert [(b.used, b.limit, b.unit) for b in bs] == [(60.0, 140.0, "node-h"), (35.0, 140.0, "node-h")]
    assert bs[0].frac == pytest.approx(60 / 140)
    assert bs[0].grant_state == "unknown"  # this fixture records no end date
    assert all(b.severity is Severity.OK for b in bs)
    assert len(run.calls) == 1
    assert run.calls[0] == ("meluxina", cfg.budget_probe)


def test_a_nearly_spent_quota_is_a_warning(fixture_dir, monkeypatch):
    monkeypatch.setattr(
        ssh, "run", _fake_run("account=p1 used=130 limit=140 unit=node-h\naccount=p2 used=1 limit=140 unit=node-h")
    )
    cfg = next(c for c in config.load_clusters(fixture_dir) if c.name == "meluxina")
    b = _probe(cfg)[0]
    assert b.frac > budget.HIGH_FRAC and b.severity is Severity.WARN


def test_an_all_but_spent_quota_is_critical_and_a_full_disk_stays_a_warning():
    quota = Budget(kind=BudgetKind.QUOTA, frac=budget.CRIT_FRAC)
    disk = Budget(kind=BudgetKind.DISK, frac=0.99)
    assert (budget.budget_severity(quota), budget.budget_severity(disk)) == (Severity.CRIT, Severity.WARN)
    quota.frac = 0.97
    assert budget.budget_severity(quota) is Severity.WARN


def test_a_listed_account_with_no_row_is_an_error_not_a_zero(fixture_dir, monkeypatch):
    """On a site whose tool always prints every account, a missing row means the parse broke —
    a silent used=0 would hide a spent grant."""
    monkeypatch.setattr(ssh, "run", _fake_run("account=p1 used=60 limit=140 unit=node-h"))
    cfg = next(c for c in config.load_clusters(fixture_dir) if c.name == "meluxina")
    bs = _probe(cfg)
    assert bs[0].kind is BudgetKind.QUOTA
    assert bs[1].kind is BudgetKind.ERROR
    assert bs[1].used is None
    assert "p2" in (bs[1].note or "")


def test_a_rate_limited_probe_reports_the_sites_message(fixture_dir):
    """Meluxina's myquota within 10 s of the last call: the probe passes the [ERROR] line through,
    and in a batched reply that stdout is all that reaches the parser (stderr is dropped)."""
    cfg = next(c for c in config.load_clusters(fixture_dir) if c.name == "meluxina")
    limited = "[ERROR] Wait at least 10 seconds before executing myquota again"
    bs = budget.interpret(budget.plan(cfg), ssh.ProbeResult(rc=0, stdout=limited + "\n"))
    assert all(b.kind is BudgetKind.ERROR and b.used is None for b in bs)
    assert all(b.note == limited for b in bs)


def test_the_star_sentinel_declares_absent_rows_as_zero():
    """sreport prints no row for an account that has spent nothing, so a probe built on it prints the
    sentinel, and the account without a row reads as zero."""
    cfg = _cluster(
        name="vega",
        budget_probe="report | awk ...",
        allocations={
            "g1": {"account": "a1", "units": "gpu-core-h", "limit": 100000, "current": True},
            "g2": {"account": "a2", "units": "gpu-core-h", "limit": 100000},
        },
    )
    out = budget.plan(cfg)
    res = ssh.ProbeResult(rc=0, stdout="account=a1 used=3200 unit=gpu-core-h\naccount=* used=0 unit=gpu-core-h\n")
    bs = budget.interpret(out, res)
    assert bs[0].kind is BudgetKind.QUOTA and bs[0].used == 3200.0
    assert bs[0].limit == 100000.0  # the YAML fills what the line omits
    assert bs[1].kind is BudgetKind.QUOTA and bs[1].used == 0.0 and bs[1].frac == 0.0
    assert bs[1].limit == 100000.0


#: The shape of vega's sreport probe output (accounts and usage invented): billing-h halved to
#: gpu-core-h by the awk, both grants present, plus the sentinel that prints only when sreport itself exited 0.
VEGA_PROBE = (
    "account=acct1-users used=61440 unit=gpu-core-h\n"
    "account=acct2-users used=9216 unit=gpu-core-h\n"
    "account=* used=0 unit=gpu-core-h\n"
)


def _vega_cluster():
    return _cluster(
        name="vega",
        budget_probe="{ sreport ... && echo @@OK; } | awk ...",
        allocations={
            "acct1-users": {
                "account": "acct1-users",
                "units": "gpu-core-h",
                "limit": 100000,
                "current": True,
            },
            "acct2-users": {"account": "acct2-users", "units": "gpu-core-h", "limit": 100000},
        },
    )


def test_vega_sreport_rows_join_to_both_grants():
    """Each sreport row reaches its own grant with its own usage, not 0 for both."""
    bs = budget.interpret(budget.plan(_vega_cluster()), ssh.ProbeResult(rc=0, stdout=VEGA_PROBE))
    assert [(b.kind, b.used, b.limit) for b in bs] == [
        (BudgetKind.QUOTA, 61440.0, 100000.0),
        (BudgetKind.QUOTA, 9216.0, 100000.0),
    ]
    assert bs[0].frac == pytest.approx(61440 / 100000)
    assert bs[1].frac == pytest.approx(9216 / 100000)
    assert all(b.severity is Severity.OK for b in bs)


def test_accounts_the_registry_does_not_list_are_named_and_still_get_no_row():
    """A project granted since the file was written: the site prints it, the join drops it."""
    p = budget.plan(_vega_cluster())
    extra = "account=acct3-users used=12 unit=gpu-core-h\naccount=root used=99\naccount=acct3-users used=1\n"
    bs = budget.interpret(p, ssh.ProbeResult(rc=0, stdout=VEGA_PROBE + extra + "account=* used=0 unit=gpu-core-h\n"))
    assert p.unlisted == ["acct3-users"]  # once; neither the sentinel nor a summary row
    assert [b.account for b in bs] == ["acct1-users", "acct2-users"]
    # A fairshare line is an association, not a grant: VALE's site-wide `low` lane stays unreported.
    lanes = _cluster(name="vale", allocations={"a": {"account": "acct1"}}, budget_probe="q")
    p = budget.plan(lanes)
    budget.interpret(p, ssh.ProbeResult(rc=0, stdout="account=acct1 fairshare=0.2\naccount=low fairshare=0.9\n"))
    assert p.unlisted == []


def test_a_vega_grant_with_no_sreport_row_is_zero_not_an_error():
    """Both grants unused: sreport prints no rows at all and the probe prints only the sentinel,
    which reads as zero for each grant."""
    res = ssh.ProbeResult(rc=0, stdout="account=* used=0 unit=gpu-core-h\n")
    bs = budget.interpret(budget.plan(_vega_cluster()), res)
    assert all(b.kind is BudgetKind.QUOTA and b.used == 0.0 and b.frac == 0.0 for b in bs)


def test_a_vega_probe_that_prints_nothing_is_an_error_not_a_fleet_of_zeros():
    """A failed sreport prints no ``@@OK``, so the probe prints no sentinel, and the empty output is
    an ERROR row per grant, not 0 % used."""
    bs = budget.interpret(budget.plan(_vega_cluster()), ssh.ProbeResult(rc=0, stdout=""))
    assert all(b.kind is BudgetKind.ERROR and b.used is None for b in bs)
    assert "acct1-users" in (bs[0].note or "")


def test_a_lines_limit_beats_the_yaml_value():
    cfg = _cluster(
        name="x",
        budget_probe="tool | awk ...",
        allocations={"g": {"account": "a1", "units": "node-h", "limit": 100, "current": True}},
    )
    bs = budget.interpret(budget.plan(cfg), ssh.ProbeResult(rc=0, stdout="account=a1 used=10 limit=200\n"))
    assert bs[0].limit == 200.0 and bs[0].unit == "node-h"


def test_a_value_that_is_not_a_number_is_an_error_that_quotes_the_line():
    cfg = _cluster(name="x", budget_probe="tool", allocations={"g": {"account": "a1", "limit": 10, "current": True}})
    bs = budget.interpret(budget.plan(cfg), ssh.ProbeResult(rc=0, stdout="account=a1 used=null unit=gpu-h\n"))
    assert bs[0].kind is BudgetKind.ERROR and bs[0].note == "unparseable number in: account=a1 used=null unit=gpu-h"


@pytest.mark.parametrize("line", ["account=a1 used=nan limit=140", "account=a1 used=1 limit=inf", "account=a1 fairshare=NaN"])
def test_a_number_that_is_not_finite_is_an_error_like_any_other_unparseable_value(line):
    cfg = _cluster(name="x", budget_probe="tool", allocations={"g": {"account": "a1", "limit": 10, "current": True}})
    b = budget.interpret(budget.plan(cfg), ssh.ProbeResult(rc=0, stdout=line + "\n"))[0]
    assert b.kind is BudgetKind.ERROR and b.note == f"unparseable number in: {line}"
    assert all(math.isfinite(value) for value in (b.used, b.limit, b.fairshare, b.frac) if value is not None)


def test_no_limit_anywhere_is_an_error():
    cfg = _cluster(name="x", budget_probe="tool", allocations={"g": {"account": "a1", "current": True}})
    bs = budget.interpret(budget.plan(cfg), ssh.ProbeResult(rc=0, stdout="account=a1 used=10\n"))
    assert bs[0].kind is BudgetKind.ERROR and "limit" in (bs[0].note or "")


def test_fairshare_rows_join_and_unknown_accounts_are_ignored(probe_text, fixture_dir, monkeypatch):
    """vale: the site's `low` lane is in the output but not in the YAML — it must vanish, not crash."""
    monkeypatch.setattr(ssh, "run", _fake_run(probe_text("budget/vale_probe.txt")))
    cfg = next(c for c in config.load_clusters(fixture_dir) if c.name == "vale")
    bs = _probe(cfg)
    assert [(b.account, b.kind) for b in bs] == [("acct1", BudgetKind.FAIRSHARE), ("acct2", BudgetKind.FAIRSHARE)]
    assert bs[0].fairshare == pytest.approx(0.25)
    assert bs[0].used is None and bs[0].frac is None
    assert bs[0].severity is Severity.INFO  # reduced, not yet low priority
    assert bs[1].severity is Severity.WARN  # the second lane is a heavy user


def test_fairshare_bands(monkeypatch):
    cfg = _cluster(name="x", budget_probe="p", allocations={"a": {"account": "acct1", "current": True}})
    for value, expected in (("0.90", Severity.OK), ("0.30", Severity.INFO), ("0.05", Severity.WARN)):
        monkeypatch.setattr(ssh, "run", _fake_run(f"account=acct1 fairshare={value}"))
        assert _probe(cfg)[0].severity is expected


def test_disk_branch_on_a_box(probe_text, fixture_dir, monkeypatch):
    run = _fake_run(probe_text("disk/elm_df.txt"))
    monkeypatch.setattr(ssh, "run", run)
    cfg = next(c for c in config.load_clusters(fixture_dir) if c.name == "elm")
    bs = _probe(cfg)
    assert len(bs) == 1
    b = bs[0]
    assert b.kind is BudgetKind.DISK
    assert b.frac == 0.46 and b.unit == "bytes"
    assert b.free == 518 * 1024**3
    assert b.severity is Severity.OK
    assert budget.DISK_CMD in run.calls[0][1]


def test_a_full_disk_is_a_warning(probe_text, fixture_dir, monkeypatch):
    monkeypatch.setattr(ssh, "run", _fake_run(probe_text("disk/synth_full_df.txt")))
    cfg = next(c for c in config.load_clusters(fixture_dir) if c.name == "oak")
    b = _probe(cfg)[0]
    assert b.frac == 0.97 and b.severity is Severity.WARN


def test_raw_branch_keeps_the_sites_own_last_numeric_line(probe_text, monkeypatch):
    monkeypatch.setattr(ssh, "run", _fake_run(probe_text("budget/deucalion_cmd.txt")))
    cfg = _cluster(name="deucalion", budget_cmd="COLUMNS=200 billing", allocations={"g": {"account": "acct1"}})
    bs = _probe(cfg)
    assert len(bs) == 1  # RAW is cluster-level: one unparsed line, not one per grant
    assert bs[0].kind is BudgetKind.RAW
    assert "1800" in (bs[0].raw or "")
    assert bs[0].used is None  # nothing was parsed, and nothing pretends to have been


def test_probe_that_returns_nothing_is_an_error_not_a_zero_budget(monkeypatch):
    monkeypatch.setattr(ssh, "run", _fake_run(""))
    cfg = _cluster(name="x", budget_probe="q", allocations={"a": {"account": "acct1", "current": True}})
    b = _probe(cfg)[0]
    assert b.kind is BudgetKind.ERROR
    assert b.used is None and b.frac is None


def test_a_probe_without_allocations_adopts_its_own_rows(monkeypatch):
    """A config with a probe but no `allocations:` still renders — the output defines the rows."""
    monkeypatch.setattr(ssh, "run", _fake_run("account=a1 used=1 limit=10 unit=node-h\naccount=a2 fairshare=0.5\n"))
    bs = _probe(_cluster(name="bare", budget_probe="tool"))
    assert [(b.grant, b.kind) for b in bs] == [("a1", BudgetKind.QUOTA), ("a2", BudgetKind.FAIRSHARE)]


def test_a_pooled_allocation_without_a_limit_is_a_used_only_row(monkeypatch):
    monkeypatch.setattr(ssh, "run", _fake_run("account=acct1 used=12 unit=gpu-h"))
    cfg = _cluster(name="x", budget_probe="q", allocations={"a": {"account": "acct1", "units": "gpu-h", "pool": "owner"}})
    b = _probe(cfg)[0]
    assert (b.kind, b.used, b.limit, b.pool, b.frac, b.unit) == (BudgetKind.POOLED, 12.0, None, "owner", None, "gpu-h")
    assert b.severity is Severity.OK and b.note is None
    # The `account=*` sentinel (nothing used yet) is a pooled row with used 0, not a missing limit.
    monkeypatch.setattr(ssh, "run", _fake_run("account=* used=0 unit=gpu-h"))
    b = _probe(cfg)[0]
    assert (b.kind, b.used, b.frac) == (BudgetKind.POOLED, 0.0, None)


def test_a_row_without_a_limit_and_without_a_pool_is_still_an_error(monkeypatch):
    cfg = _cluster(name="x", budget_probe="q", allocations={"a": {"account": "acct1", "units": "gpu-h"}})
    monkeypatch.setattr(ssh, "run", _fake_run("account=acct1 used=12 unit=gpu-h"))
    b = _probe(cfg)[0]
    assert b.kind is BudgetKind.ERROR and "no limit=" in (b.note or "")
    monkeypatch.setattr(ssh, "run", _fake_run("account=* used=0 unit=gpu-h"))
    b = _probe(cfg)[0]
    assert b.kind is BudgetKind.ERROR and "no `limit:`" in (b.note or "")


def test_no_budget_command_at_all_is_a_normal_sparse_row(monkeypatch):
    b = _probe(_cluster(name="sparse", ssh="sparse"))[0]
    assert b.kind is BudgetKind.NONE
    assert b.note == "no probe configured"
    assert b.severity is Severity.UNKNOWN


def test_no_budget_command_keeps_each_grant_of_the_file_with_its_end_date():
    cfg = _cluster(
        name="sparse",
        ssh="sparse",
        allocations={"main": {"account": "acct-a", "limit": 1000, "units": "node-h", "ends": "2020-01-01"}},
    )
    b = _probe(cfg)[0]
    assert (b.grant, b.account, b.kind, b.note) == ("main", "acct-a", BudgetKind.NONE, "no probe configured")
    assert b.ends is not None and b.grant_state == "expired" and b.severity is Severity.CRIT


def test_expired_grant_is_critical_and_still_reported(monkeypatch):
    """A date-expired grant stays in the view (red ENDED + CRIT) until removed from the YAML."""
    monkeypatch.setattr(ssh, "run", _fake_run("account=acct1 used=1 limit=100 unit=node-h"))
    cfg = _cluster(
        name="old",
        budget_probe="q",
        allocations={"g": {"account": "acct1", "current": True, "ends": "2020-01-01", "limit": 100}},
    )
    b = _probe(cfg)[0]
    assert b.grant_state == "expired"
    assert b.severity is Severity.CRIT
    assert b.days_left is not None and b.days_left < 0


def test_a_dead_status_allocation_is_dropped_from_the_view():
    cfg = _cluster(
        name="x",
        budget_probe="q",
        allocations={
            "live": {"account": "a1", "current": True, "limit": 10},
            "gone": {"account": "a0", "status": "expired"},
        },
    )
    assert [b.account for b in budget.plan(cfg).budgets] == ["a1"]
