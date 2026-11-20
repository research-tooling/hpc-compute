"""Config loader tests: all offline, against the fixture registry and files written by the tests."""

import json
from datetime import date
from pathlib import Path

import pytest

from compute import config
from compute.model import Kind

TODAY = date(2026, 8, 5)

#: The cluster files this repository ships: the fixtures and the site recipes under src/compute/sites/.
#: Each gets the registry-wide checks below.
FIXTURE_CLUSTERS = Path(__file__).parent / "fixtures" / "clusters"
SITE_RECIPES = Path(__file__).parent.parent / "src" / "compute" / "sites"
SHIPPED_REGISTRIES = [FIXTURE_CLUSTERS, SITE_RECIPES]


def test_both_shipped_registries_exist():
    assert [d.name for d in SHIPPED_REGISTRIES if not d.is_dir()] == []


def _by_name(cfgs):
    return {c.name: c for c in cfgs}


def test_loads_every_fixture_with_the_right_kind(fixture_dir: Path):
    cfgs = _by_name(config.load_clusters(fixture_dir))
    assert set(cfgs) == {
        "altiplano",
        "deucalion",
        "elm",
        "launchonly",
        "meluxina",
        "musica-inn",
        "musica-lnz",
        "musica-vie",
        "oak",
        "sparse",
        "vale",
        "vega",
    }
    assert cfgs["vale"].kind is Kind.SLURM
    assert cfgs["altiplano"].kind is Kind.SLURM
    assert all(cfgs[n].kind is Kind.SLURM for n in ("musica-vie", "musica-inn", "musica-lnz"))
    assert cfgs["meluxina"].kind is Kind.SLURM
    assert cfgs["deucalion"].kind is Kind.SLURM
    assert cfgs["vega"].kind is Kind.SLURM
    assert cfgs["elm"].kind is Kind.BOX
    assert cfgs["oak"].kind is Kind.BOX
    assert all(c.error is None for c in cfgs.values())


def test_underscore_prefixed_files_are_skipped(fixture_dir: Path):
    assert (fixture_dir / "_TEMPLATE.yaml").is_file()
    assert "template" not in _by_name(config.load_clusters(fixture_dir))


def test_allocations_parse_with_units_limits_and_current(fixture_dir: Path):
    cfgs = _by_name(config.load_clusters(fixture_dir))
    assert (
        sum(len(c.allocations) for c in cfgs.values()) == 12
    )  # deucalion 2 + meluxina 2 + vale 2 + vega 2 + altiplano 1 + musica 3

    altiplano = cfgs["altiplano"]
    assert set(altiplano.allocations) == {"acct1"}
    assert altiplano.allocations["acct1"].units == "gpu-h"
    assert altiplano.allocations["acct1"].limit == 2400.0
    assert altiplano.allocations["acct1"].current is True
    # the one metered grant in the fixtures with a confirmed end date (from the award)
    assert altiplano.allocations["acct1"].ends == date(2027, 4, 30)

    # MUSICA: one shared pool. The limit and end date sit on musica-vie only; inn and lnz carry the
    # same account and draw on it with `pool:`.
    vie = cfgs["musica-vie"].allocations["acct1"]
    assert (vie.units, vie.limit, vie.ends, vie.current) == ("gpu-h", 2500.0, date(2027, 5, 31), True)
    for name in ("musica-inn", "musica-lnz"):
        other = cfgs[name].allocations["acct1"]
        assert (other.units, other.limit, other.pool, other.ends, other.current) == ("gpu-h", None, "musica-vie", None, True)

    deucalion = cfgs["deucalion"]
    assert set(deucalion.allocations) == {"proj1", "proj2"}
    assert deucalion.allocations["proj1"].account == "proj1acct"
    assert deucalion.allocations["proj1"].limit == 1800.0
    assert deucalion.allocations["proj1"].units == "node-h"
    assert deucalion.allocations["proj1"].current is True
    assert deucalion.allocations["proj2"].current is False
    # `ends` is unset on both grants -> unknown, never a guessed date.
    assert deucalion.allocations["proj1"].ends is None
    assert config.allocation_state(deucalion.allocations["proj1"], TODAY) == "unknown"

    # An unmetered university cluster: accounts, but no limit and no end date.
    vale = cfgs["vale"]
    assert vale.allocations["acct1"].limit is None
    assert vale.allocations["acct1"].ends is None
    assert vale.node_overview == ["p_acct1_gres"]
    assert vale.default_partition == "p_acct1_gres"


def test_selected_allocation_is_the_current_one(fixture_dir: Path):
    cfgs = _by_name(config.load_clusters(fixture_dir))
    assert config.select_allocation(cfgs["meluxina"], TODAY).name == "p1"
    assert config.select_allocation(cfgs["vale"], TODAY).name == "acct1"
    assert config.select_allocation(cfgs["deucalion"], TODAY).name == "proj1"
    assert config.select_allocation(cfgs["elm"], TODAY).name is None  # a box has no grants


def test_keys_only_the_job_submission_skill_reads_are_ignored_but_recorded(fixture_dir: Path):
    cfgs = _by_name(config.load_clusters(fixture_dir))
    ignored = cfgs["launchonly"].ignored_keys
    for key in ("transfer_node", "cuda_module", "umask", "partitions", "partition_time_caps", "max_gpus_per_job"):
        assert key in ignored
    assert cfgs["launchonly"].name == "launchonly"  # falls back to the filename

    # Keys that are read never show up as ignored.
    meluxina = cfgs["meluxina"]
    assert "internet" not in meluxina.ignored_keys
    assert "defaults" not in meluxina.ignored_keys
    assert "allocations" not in meluxina.ignored_keys
    assert "unset_slurm_env" in cfgs["deucalion"].ignored_keys


def test_an_empty_registry_says_so_instead_of_blaming_the_argument(tmp_path, monkeypatch, capsys):
    """A machine installed straight from git has the CLI but no registry, and every command hits
    this path — pointing at the missing config beats reporting a mismatch against nothing."""
    from compute import cli

    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path))
    monkeypatch.setenv("TERM", "xterm")
    for stream in ("stdin", "stdout", "stderr"):  # `hpc watch` gets as far as picking its servers only on a terminal
        monkeypatch.setattr(getattr(cli.sys, stream), "isatty", lambda: True)
    for command in (["jobs", "vale"], ["html"], ["watch"]):
        assert cli.main(command) == 1
        empty = capsys.readouterr().err
        assert "no servers configured" in empty and "vale" not in empty and "None" not in empty

    (tmp_path / "one.yaml").write_text("name: one\nscheduler: slurm\nssh: one\n")
    for command in (["jobs", "vale"], ["watch", "vale"]):
        assert cli.main(command) == 1
        assert "no server matches 'vale'" in capsys.readouterr().err  # a real typo still names it


def test_the_inventory_names_an_air_gapped_site_and_stays_quiet_otherwise(fixture_dir: Path, capsys):
    """An air gap changes how a job must be written, so `hpc doctor` has to say it out loud."""
    from compute import cli, doctor

    cli._print_inventory(doctor.check(fixture_dir, TODAY))
    lines = [ln.strip() for ln in capsys.readouterr().out.splitlines() if "internet:" in ln]
    assert len(lines) == 1 and "air-gapped" in lines[0]  # deucalion only — not the reachable sites


def test_both_internet_reachabilities_are_read(fixture_dir: Path):
    """Login and compute reachability are read separately, so an air-gapped site does not look normal."""
    cfgs = _by_name(config.load_clusters(fixture_dir))
    assert (cfgs["deucalion"].internet_login, cfgs["deucalion"].internet_compute) == (True, False)
    assert (cfgs["meluxina"].internet_login, cfgs["meluxina"].internet_compute) == (True, True)
    # Unstated is not the same as False: a site nobody has checked must not be called air-gapped.
    assert cfgs["sparse"].internet_compute is None


def test_sparse_config_degrades_to_defaults(fixture_dir: Path):
    sparse = _by_name(config.load_clusters(fixture_dir))["sparse"]
    assert sparse.ssh == "sparse-alias"
    assert sparse.kind is Kind.SLURM  # scheduler unset -> slurm
    assert sparse.allocations == {}
    assert sparse.budget_probe is None
    assert sparse.node_overview is None
    assert sparse.budget_min_interval == 20


@pytest.mark.parametrize(("written", "read"), [("0", 0), ("0.5", 0.5), ("45", 45), ("null", 20)])
def test_a_budget_floor_of_zero_is_zero_and_not_the_default(tmp_path: Path, written, read):
    """0 switches the floor off (``gate.floor``, ``collect.reusable_budgets``); only a missing key is 20."""
    (tmp_path / "x.yaml").write_text(f"budget_min_interval: {written}\n")
    (cfg,) = config.load_clusters(tmp_path)
    assert cfg.budget_min_interval == read and cfg.problems == []


def test_ssh_alias_defaults_to_the_cluster_name(tmp_path: Path):
    (tmp_path / "far.yaml").write_text("scheduler: slurm\nfs_root: /projects/far\n")
    (cfg,) = config.load_clusters(tmp_path)
    assert cfg.ssh == "far"


def test_ssh_multiplex_is_off_unless_the_file_says_true_and_only_those_aliases_are_declared(tmp_path: Path, monkeypatch):
    from compute.probes import ssh

    declared = []
    monkeypatch.setattr(ssh, "set_multiplex", lambda aliases: declared.append(sorted(aliases)))
    (tmp_path / "box.yaml").write_text("scheduler: none\nssh: box-alias\nssh_multiplex: true\n")
    (tmp_path / "far.yaml").write_text("scheduler: slurm\nfs_root: /projects/far\n")
    (tmp_path / "odd.yaml").write_text("scheduler: none\nssh_multiplex: 'yes'\n")
    cfgs = _by_name(config.load_clusters(tmp_path))
    assert [cfgs[n].ssh_multiplex for n in ("box", "far", "odd")] == [True, False, False]
    assert declared == [["box-alias"]] and "ssh_multiplex" not in cfgs["box"].ignored_keys


def test_an_unparsable_optional_value_or_unknown_key_is_a_doctor_warning_and_the_file_still_loads(tmp_path: Path):
    """Each of these is reported as a warning, and neither the file nor the rest of the registry fails to load."""
    from compute import doctor

    (tmp_path / "odd.yaml").write_text(
        "name: odd\nscheduler: slurm\nfs_root: /projects/odd\n"
        "budget_min_interval: abc\nprobe_interval: 1m\nnode_overview: 5\nbudget_prob: myquota\numask: '0027'\n"
        "internet: {login: true, compue: false}\n"
        "allocations:\n"
        "  a:\n    account: acct1\n    current: true\n    ends: 2027-13-01\n    limit: '1000 h'\n"
        "  b:\n    account: acct2\n    end: 2027-07-31\n    limit: 1000\n"
    )
    (tmp_path / "fine.yaml").write_text("name: fine\nscheduler: none\n")
    cfgs = _by_name(config.load_clusters(tmp_path))
    odd, a, b = cfgs["odd"], cfgs["odd"].allocations["a"], cfgs["odd"].allocations["b"]
    assert odd.error is None and cfgs["fine"].error is None and cfgs["fine"].problems == []
    assert (odd.budget_min_interval, odd.probe_interval, odd.node_overview) == (20, None, None)
    assert (a.ends, a.limit, b.ends, b.limit) == (None, None, None, 1000.0)

    found = {
        (f.code, f.message.split(":")[0], f.allocation) for f in doctor.check(tmp_path, TODAY).findings if f.level == "warn"
    }
    assert found >= {
        ("BAD_VALUE", "budget_min_interval", None),
        ("BAD_VALUE", "probe_interval", None),
        ("BAD_VALUE", "node_overview", None),
        ("BAD_VALUE", "allocations.a.ends", "a"),
        ("BAD_VALUE", "allocations.a.limit", "a"),
        ("UNKNOWN_KEY", "allocations.b.end", "b"),
        ("UNKNOWN_KEY", "budget_prob", None),
        ("UNKNOWN_KEY", "internet.compue", None),
    }
    assert not any(
        "umask" in f.message for f in doctor.check(tmp_path, TODAY).findings
    )  # read by the job-submission skill: not unknown


def test_an_alias_or_partition_that_could_not_sit_on_a_command_line_is_a_load_error_for_that_cluster(tmp_path: Path):
    from compute import doctor

    bad = {
        "option": "ssh: '-oProxyCommand=touch pwned'\n",
        "spaced": "ssh: 'host; id'\n",
        "overview": "node_overview: ['gpu; id']\n",
        "default": "defaults: {partition: '$(id)'}\n",
        "partitions": "partitions: [cpu, '-gpu']\n",
    }
    for stem, line in bad.items():
        (tmp_path / f"{stem}.yaml").write_text(f"scheduler: slurm\nfs_root: /projects/x\nbudget_probe: myquota\n{line}")
    (tmp_path / "fine.yaml").write_text(
        "ssh: user1@login.example.org\nnode_overview: [p_gres, normal-a100-40]\ndefaults: {partition: gpu}\n"
    )
    cfgs = _by_name(config.load_clusters(tmp_path))
    for stem in bad:
        assert cfgs[stem].error and cfgs[stem].ssh is None and cfgs[stem].budget_probe is None, stem
        assert cfgs[stem].node_overview is None and cfgs[stem].default_partition is None
    assert cfgs["fine"].error is None and cfgs["fine"].node_overview == ["p_gres", "normal-a100-40"]
    failed = [f.cluster for f in doctor.check(tmp_path, TODAY).findings if f.code == "LOAD_FAILED"]
    assert sorted(failed) == sorted(bad)


def test_a_name_that_is_not_the_file_name_warns_and_a_second_file_with_the_same_name_does_not_load(tmp_path: Path):
    from compute import doctor

    (tmp_path / "alpha.yaml").write_text("name: alpha\nscheduler: none\n")
    (tmp_path / "copy.yaml").write_text("name: alpha\nscheduler: none\n")
    (tmp_path / "old.yaml").write_text("name: renamed\nscheduler: none\n")
    cfgs = _by_name(config.load_clusters(tmp_path))
    assert sorted(cfgs) == ["alpha", "copy", "renamed"]
    assert cfgs["alpha"].error is None and cfgs["alpha"].source.endswith("alpha.yaml")
    assert "already used by alpha.yaml — change `name:` in copy.yaml" in cfgs["copy"].error
    codes = {(f.code, f.cluster) for f in doctor.check(tmp_path, TODAY).findings}
    assert ("NAME_MISMATCH", "renamed") in codes and ("LOAD_FAILED", "copy") in codes


def test_no_two_servers_share_a_name_whatever_chain_of_names_the_files_declare(tmp_path: Path):
    """``x.yaml`` declares the name of ``good.yaml`` and loses it, so it falls back to ``x``, which ``y.yaml``
    declares; ``y.yaml`` then loses too. Each losing file is a load error that names the file to change."""
    from compute import doctor

    (tmp_path / "good.yaml").write_text("scheduler: none\n")
    (tmp_path / "x.yaml").write_text("name: good\nscheduler: none\n")
    (tmp_path / "y.yaml").write_text("name: x\nscheduler: none\n")
    (tmp_path / "z.yaml").write_text("name: y\nscheduler: none\n")
    cfgs = config.load_clusters(tmp_path)
    assert [(c.name, Path(c.source).name, c.error is None) for c in cfgs] == [
        ("good", "good.yaml", True), ("x", "x.yaml", False), ("y", "y.yaml", False), ("z", "z.yaml", False),
    ]  # fmt: skip
    errors = {c.name: c.error for c in cfgs if c.error}
    assert errors["x"] == "name: 'good' is already used by good.yaml — change `name:` in x.yaml"
    assert errors["y"] == "name: 'x' is already used by x.yaml — change `name:` in y.yaml"
    assert errors["z"] == "name: 'y' is already used by y.yaml — change `name:` in z.yaml"
    failed = sorted(f.cluster for f in doctor.check(tmp_path, TODAY).findings if f.code == "LOAD_FAILED")
    assert failed == ["x", "y", "z"]


@pytest.mark.parametrize("registry", SHIPPED_REGISTRIES, ids=lambda d: d.name)
def test_every_shipped_cluster_file_loads_without_errors_or_unknown_keys(registry: Path, monkeypatch):
    """Every cluster file in the repository. `_`-prefixed files (the template) are not loaded."""
    from compute import doctor
    from compute.probes import ssh

    monkeypatch.setattr(ssh, "_multiplex", frozenset())  # load_clusters declares the files' opt-ins; undo that after
    cfgs = config.load_clusters(registry)
    assert len(cfgs) == len([p for p in registry.glob("*.yaml") if not p.stem.startswith("_")]) >= 1
    assert [(c.name, c.error) for c in cfgs if c.error] == []
    assert [(c.name, p.code, p.message.split(":")[0]) for c in cfgs for p in c.problems] == []
    assert all(Path(c.source).stem == c.name for c in cfgs)
    config_codes = {"LOAD_FAILED", "UNKNOWN_KEY", "BAD_VALUE", "NAME_MISMATCH", "BAD_SCHEDULER", "ALLOC_BAD_ACCOUNT"}
    assert [(f.cluster, f.code) for f in doctor.check(registry).findings if f.code in config_codes] == []


def test_running_on_the_box_itself_probes_locally(monkeypatch):
    """On oak itself the tool does not ssh into its own host: the keys for it are on another machine."""
    monkeypatch.setattr(config, "local_hostnames", lambda: frozenset({"oak"}))
    cfg = config.parse_cluster({"name": "oak", "scheduler": "none"}, stem="oak")
    assert config.is_local(cfg)
    assert config.ssh_alias(cfg) is None


def test_hostname_detection_leaves_other_servers_on_ssh(monkeypatch):
    monkeypatch.setattr(config, "local_hostnames", lambda: frozenset({"oak"}))
    twin = config.parse_cluster({"name": "elm", "scheduler": "none"}, stem="elm")
    assert not config.is_local(twin)
    assert config.ssh_alias(twin) == "elm"


def test_hostname_detection_matches_the_ssh_alias_host_too(monkeypatch):
    """A cluster named for humans still probes locally when its `ssh` points at this machine."""
    monkeypatch.setattr(config, "local_hostnames", lambda: frozenset({"gpubox01"}))
    cfg = config.parse_cluster({"name": "workbox", "ssh": "user@gpubox01.example.org"}, stem="workbox")
    assert config.is_local(cfg)
    assert config.ssh_alias(cfg) is None


def test_local_hostnames_carries_the_short_and_full_name(monkeypatch):
    monkeypatch.setattr(config.socket, "gethostname", lambda: "Oak.lab.example.org")
    config.local_hostnames.cache_clear()
    try:
        assert config.local_hostnames() == frozenset({"oak.lab.example.org", "oak"})
    finally:
        config.local_hostnames.cache_clear()


def test_config_dir_prefers_the_environment_override(tmp_path: Path, monkeypatch):
    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path))
    assert config.config_dir() == tmp_path
    assert config.candidate_dirs()[0] == tmp_path


def test_two_current_allocations_are_ambiguous_not_guessed(tmp_path: Path):
    (tmp_path / "twin.yaml").write_text(
        "name: twin\nscheduler: slurm\nfs_root: /projects/twin\n"
        "allocations:\n"
        "  a:\n    account: acct1\n    current: true\n"
        "  b:\n    account: acct2\n    current: true\n"
    )
    (cfg,) = config.load_clusters(tmp_path)
    choice = config.select_allocation(cfg, TODAY)
    assert choice.ambiguous is True
    assert choice.name is None
    assert sorted(choice.candidates) == ["a", "b"]


def test_single_allocation_without_current_is_selected(tmp_path: Path):
    (tmp_path / "solo.yaml").write_text(
        "name: solo\nscheduler: slurm\nfs_root: /projects/solo\nallocations:\n  only:\n    account: acct1\n"
    )
    (cfg,) = config.load_clusters(tmp_path)
    choice = config.select_allocation(cfg, TODAY)
    assert (choice.name, choice.ambiguous) == ("only", False)


def test_doctor_flags_a_stale_account_template_probe(tmp_path: Path):
    """`{account}` is not substituted: a probe carrying the placeholder would run with a literal
    `{account}` in the shell and match nothing, so doctor reports it."""
    from compute import doctor

    (tmp_path / "stale.yaml").write_text(
        "name: stale\nscheduler: slurm\nfs_root: /projects/s\n"
        "budget_probe: \"tool | grep -F -- '{account}'\"\n"
        "allocations:\n  g:\n    account: acct1\n    current: true\n"
    )
    findings = doctor.check(tmp_path, TODAY).findings
    assert "PROBE_STALE_TEMPLATE" in [f.code for f in findings]


def test_a_monthly_quota_is_marked_on_its_allocation_and_any_other_value_is_reported(tmp_path: Path):
    (tmp_path / "month.yaml").write_text(
        "name: month\nscheduler: slurm\nfs_root: /projects/m\n"
        "allocations:\n"
        "  a:\n    account: acct1\n    limit: 100\n    resets: monthly\n    ends: 2027-06-30\n    current: true\n"
        "  b:\n    account: acct2\n    limit: 100\n    resets: weekly\n"
    )
    (cfg,) = config.load_clusters(tmp_path)
    assert [(name, a.resets) for name, a in cfg.allocations.items()] == [("a", "monthly"), ("b", None)]
    assert [p.message.split(":")[0] for p in cfg.problems] == ["allocations.b.resets"]


def test_doctor_flags_an_allocation_missing_from_a_literal_account_list(tmp_path: Path):
    """`sreport … account=<a>,<b>` asks for the accounts it names; a grant added to `allocations:`
    alone is never asked for, and the `account=*` line then reports it as unused."""
    from compute import doctor

    grants = (
        "allocations:\n  old:\n    account: acct2-users\n    current: true\n"
        "  new:\n    account: acct2-users-b\n  gone:\n    account: acct0-001\n    status: expired\n"
    )
    (tmp_path / "listed.yaml").write_text(
        "name: listed\nscheduler: slurm\nfs_root: /p\n"
        'budget_probe: "sreport -nP cluster AccountUtilizationByUser account=acct2-users start=2026-01-01"\n' + grants
    )
    # No account ID in the text: the site tool lists whatever the user has, nothing can be left out.
    (tmp_path / "agnostic.yaml").write_text("name: agnostic\nscheduler: slurm\nfs_root: /p\nbudget_probe: billing\n" + grants)
    findings = doctor.check(tmp_path, TODAY).findings
    assert [(f.cluster, f.allocation, f.level) for f in findings if f.code == "ALLOCATION_NOT_PROBED"] == [
        ("listed", "new", "warn")
    ]


@pytest.mark.parametrize("registry", SHIPPED_REGISTRIES, ids=lambda d: d.name)
def test_every_shipped_allocation_is_asked_for_by_its_budget_probe(registry: Path, monkeypatch):
    from compute import doctor
    from compute.probes import ssh

    monkeypatch.setattr(ssh, "_multiplex", frozenset())  # load_clusters declares the files' opt-ins; undo that after
    cfgs = [c for c in config.load_clusters(registry) if c.budget_probe]
    if registry == FIXTURE_CLUSTERS:
        assert len(cfgs) >= 2  # the scan must not pass on nothing
    assert [(c.name, doctor.unprobed_allocations(c)) for c in cfgs if doctor.unprobed_allocations(c)] == []


def test_select_allocations_reports_every_grant_in_yaml_order(tmp_path: Path):
    """The budget view's roster: all of them (the multi-account point), minus dead-status ones,
    with date-expired grants kept so they render ENDED and alert until removed from the YAML."""
    (tmp_path / "many.yaml").write_text(
        "name: many\nscheduler: slurm\nfs_root: /projects/many\n"
        "allocations:\n"
        "  b:\n    account: acct2\n"
        "  a:\n    account: acct1\n    current: true\n"
        "  old:\n    account: acct0\n    ends: 2020-01-01\n"
        "  dead:\n    account: acct9\n    status: disabled\n"
    )
    (cfg,) = config.load_clusters(tmp_path)
    assert [n for n, _ in config.select_allocations(cfg)] == ["b", "a", "old"]
    assert config.select_allocations(config.parse_cluster({"name": "x"}, stem="x")) == []


def test_allocation_state_boundaries():
    def state(days: int) -> str:
        return config.allocation_state(config.Allocation(account="a", ends=_plus(days)), TODAY)

    assert state(31) == "active"
    assert state(30) == "expiring"  # <= 30 days left
    assert state(29) == "expiring"
    assert state(0) == "expiring"
    assert state(-1) == "expired"
    assert config.allocation_state(config.Allocation(account="a"), TODAY) == "unknown"
    # An explicit status always beats the date.
    live_but_disabled = config.Allocation(account="a", ends=_plus(365), status="disabled")
    assert config.allocation_state(live_but_disabled, TODAY) == "expired"


def test_days_left():
    assert config.days_left(config.Allocation(account="a", ends=_plus(12)), TODAY) == 12
    assert config.days_left(config.Allocation(account="a"), TODAY) is None


def test_account_regex_rejects_shell_metacharacters():
    assert config.valid_account("p1")
    assert config.valid_account("proj-dev-2026x07-123g")
    assert config.valid_account("proj.a_b@site:1")
    assert not config.valid_account("bad;account")
    assert not config.valid_account("a{b}")
    assert not config.valid_account("a b")
    assert not config.valid_account("$(id)")
    assert not config.valid_account("")


def test_an_account_yaml_reads_as_a_number_loads_as_text_and_says_to_quote_it(tmp_path: Path):
    """``account: 12345`` is a number to YAML. Every later step takes an account for a string (the
    join with the probe's lines, the doctor's checks), so it is read as its digits and reported."""
    from compute import doctor

    (tmp_path / "num.yaml").write_text(
        "name: num\nfs_root: /p\nallocations:\n"
        '  a: {account: 12345, current: true}\n  b: {account: [x]}\n  c: {account: "0123"}\n'
    )
    (cfg,) = config.load_clusters(tmp_path)
    assert [a.account for a in cfg.allocations.values()] == ["12345", None, "0123"]
    assert [(p.code, p.allocation) for p in cfg.problems] == [("BAD_VALUE", "a"), ("BAD_VALUE", "b")]
    assert "quote it" in cfg.problems[0].message and "'12345'" in cfg.problems[0].message
    codes = [(f.code, f.allocation) for f in doctor.check(tmp_path, TODAY).findings]  # the doctor's checks take the text
    assert ("BAD_VALUE", "a") in codes and ("ALLOC_NO_ACCOUNT", "b") in codes and ("ALLOC_BAD_ACCOUNT", "a") not in codes


def _plus(days: int) -> date:
    return date.fromordinal(TODAY.toordinal() + days)


def test_a_value_of_the_wrong_type_in_a_string_key_is_reported_and_read_as_unset(tmp_path: Path):
    from compute import doctor

    (tmp_path / "odd.yaml").write_text(
        "name: odd\nfs_root: [x]\nstatus: 5\nstatus_note: {a: 1}\nlabel: !!binary aGVsbG8=\naccounting: 5\n"
        "auth_hint: [x]\nallocations:\n  a: {account: acct1, units: [h], fs_root: 5, status: [x], limit: 10}\n"
    )
    (cfg,) = config.load_clusters(tmp_path)
    alloc = cfg.allocations["a"]
    assert (cfg.fs_root, cfg.status, cfg.status_note, cfg.label, cfg.accounting, cfg.auth_hint) == (None,) * 6
    assert (alloc.units, alloc.fs_root, alloc.status, alloc.limit) == (None, None, None, 10.0)
    assert sorted(p.message.split(":")[0] for p in cfg.problems) == [
        "accounting", "allocations.a.fs_root", "allocations.a.status", "allocations.a.units",
        "auth_hint", "fs_root", "label", "status", "status_note",
    ]  # fmt: skip
    assert {p.code for p in cfg.problems} == {"BAD_VALUE"}
    assert doctor.check(tmp_path, TODAY).exit_code == 2


def test_a_datetime_in_ends_is_read_as_its_date(tmp_path: Path):
    (tmp_path / "dt.yaml").write_text(
        "name: dt\nallocations:\n"
        "  a: {account: a1, ends: 2027-01-01 10:00:00}\n  b: {account: b1, ends: 2027-01-02T10:00:00Z}\n"
    )
    (cfg,) = config.load_clusters(tmp_path)
    assert [a.ends for a in cfg.allocations.values()] == [date(2027, 1, 1), date(2027, 1, 2)]
    assert config.days_left(cfg.allocations["a"], TODAY) == (date(2027, 1, 1) - TODAY).days
    assert cfg.problems == []


@pytest.mark.parametrize(
    "text",
    [
        "label: " + "[" * 2000 + "]" * 2000 + "\n",
        "ssh: h\nallocations: {g: {account: a, limit: 1" + "0" * 400 + "}}\n",
        "status: !!binary aGVsbG8=\nname: !!binary aGVsbG8=\n",
        "label: !!set {a, b}\n",
    ],
    ids=["deep", "huge-int", "binary", "set"],
)
def test_no_value_in_a_cluster_file_stops_a_command(tmp_path: Path, monkeypatch, capsys, text):
    from compute import cli

    (tmp_path / "odd.yaml").write_text(text)
    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path))
    assert cli.main(["doctor", "--json"]) in (0, 2)
    assert json.loads(capsys.readouterr().out)["clusters"][0]["name"] == "odd"
    assert cli.main(["--cached", "--color", "never"]) == 1  # no cache yet: a plain error, not a crash
    assert "no cached snapshot" in capsys.readouterr().err


@pytest.mark.parametrize("key", ["local", "current", "ssh_multiplex", "internet.compute"])
def test_only_a_real_boolean_counts_as_true(tmp_path: Path, key):
    lines = {
        "local": 'local: "false"\nscheduler: none\n',
        "current": 'allocations:\n  a: {account: a1, current: "false"}\n',
        "ssh_multiplex": 'ssh_multiplex: "yes"\n',
        "internet.compute": 'internet: {login: true, compute: "false"}\n',
    }
    (tmp_path / "q.yaml").write_text("name: q\n" + lines[key])
    (cfg,) = config.load_clusters(tmp_path)
    assert (cfg.local, cfg.ssh_multiplex, cfg.internet_compute) == (False, False, None)
    assert not any(a.current for a in cfg.allocations.values())
    ((code, field),) = [(p.code, p.message.split(":")[0]) for p in cfg.problems]
    assert code == "BAD_VALUE" and field.endswith(key.split(".")[-1])


def test_a_key_written_twice_is_reported(tmp_path: Path):
    (tmp_path / "dup.yaml").write_text(
        "name: dup\nallocations:\n  a: {account: a1}\nallocations:\n  b: {account: b1, account: b2}\n"
        "base: &base {account: c1}\n"
    )
    (cfg,) = config.load_clusters(tmp_path)
    assert list(cfg.allocations) == ["b"]  # YAML keeps the last one
    assert sorted(p.message.split(":")[0] for p in cfg.problems if p.code == "DUPLICATE_KEY") == ["account", "allocations"]
    (tmp_path / "dup.yaml").write_text("name: dup\nx: &x {account: a1, limit: 5}\nallocations:\n  a: {<<: *x, limit: 9}\n")
    (cfg,) = config.load_clusters(tmp_path)
    assert cfg.allocations["a"].limit == 9 and not any(p.code == "DUPLICATE_KEY" for p in cfg.problems)


def test_a_misspelled_status_is_reported_and_read_as_unset(tmp_path: Path):
    (tmp_path / "s.yaml").write_text("name: s\nstatus: disable\nallocations:\n  a: {account: a1, status: expird}\n")
    (cfg,) = config.load_clusters(tmp_path)
    assert cfg.status is None and cfg.allocations["a"].status is None
    assert sorted(p.message for p in cfg.problems) == [
        "allocations.a.status: 'expird' is not a known status (access_expired, disabled, expired); read as unset",
        "status: 'disable' is not a known status (access_expired, disabled); read as unset",
    ]


def test_a_name_that_is_not_a_server_name_is_reported_and_the_file_name_is_used(tmp_path: Path):
    for stem, line in (("up", "name: ../escaped\n"), ("listed", "name: [a, b]\n"), ("dotted", "name: .hidden\n")):
        (tmp_path / f"{stem}.yaml").write_text(line + "scheduler: none\n")
    cfgs = _by_name(config.load_clusters(tmp_path))
    assert sorted(cfgs) == ["dotted", "listed", "up"]
    assert all([p.code for p in cfg.problems] == ["BAD_VALUE"] for cfg in cfgs.values())
    assert [config.valid_name(n) for n in ("vega", "musica-vie", "a.b_c", "../x", "x/y", "-x", ".x", "_x", "", 5)] == [
        True, True, True, False, False, False, False, False, False, False,
    ]  # fmt: skip


def _strings(value) -> list[str]:
    """Every string inside a loaded config, however deeply nested."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in _strings(k) + _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for item in value for s in _strings(item)]
    return []


def test_a_control_character_in_a_printed_value_is_reported_and_read_as_unset(tmp_path: Path):
    """The views print these values as written, so an ESC in one would reach the terminal. YAML's
    double-quoted ``\\e`` is ESC; ``\\u202E`` reverses the text printed after it."""
    from dataclasses import asdict

    from compute import doctor

    (tmp_path / "esc.yaml").write_text(
        'name: esc\nfs_root: "/p\\e[2J"\nlabel: "red\\e[31m"\nstatus: "disabled\\e"\nstatus_note: "note\\e]0;x\\a"\n'
        'accounting: "acc\\e"\nauth_hint: "hint\\u202Eevil"\n'
        "allocations:\n"
        '  a: {account: "acct\\e", units: "h\\e", fs_root: "/q\\e", pool: "p\\e", current: true}\n'
        '  "b\\e": {account: acct2}\n'
        "  c: {account: acct3, units: node-h}\n"
        'budget_probe: "myquota\\n"\n'
    )
    (cfg,) = config.load_clusters(tmp_path)
    assert cfg.error is None
    assert (cfg.fs_root, cfg.label, cfg.status, cfg.status_note, cfg.accounting, cfg.auth_hint) == (None,) * 6
    assert list(cfg.allocations) == ["a", "c"]  # the entry whose name carries ESC is not read
    a = cfg.allocations["a"]
    assert (a.account, a.units, a.fs_root, a.pool, a.current) == (None, None, None, None, True)
    assert cfg.allocations["c"].units == "node-h" and cfg.budget_probe == "myquota\n"  # shell text is not printed
    assert sorted(p.message.split(":")[0] for p in cfg.problems) == [
        "accounting", "allocations", "allocations.a.account", "allocations.a.fs_root", "allocations.a.pool",
        "allocations.a.units", "auth_hint", "fs_root", "label", "status", "status_note",
    ]  # fmt: skip
    assert {p.code for p in cfg.problems} == {"BAD_VALUE"}
    assert all("control characters; " in p.message and "\x1b" not in p.message for p in cfg.problems)
    assert [s for s in _strings(asdict(cfg)) if "\x1b" in s or chr(0x202E) in s] == []
    assert ("BAD_VALUE", "a") in {(f.code, f.allocation) for f in doctor.check(tmp_path, TODAY).findings}


def test_a_file_whose_name_does_not_end_in_yaml_is_reported(tmp_path: Path):
    from compute import doctor

    (tmp_path / "read.yaml").write_text("name: read\nscheduler: none\n")
    (tmp_path / "short.yml").write_text("name: short\nscheduler: none\n")
    (tmp_path / "upper.YAML").write_text("name: upper\nscheduler: none\n")
    (tmp_path / "notes.txt").write_text("not a cluster file\n")
    findings = [(f.code, f.message.split(" ")[0]) for f in doctor.check(tmp_path, TODAY).findings]
    assert findings == [("FILE_NOT_READ", "short.yml"), ("FILE_NOT_READ", "upper.YAML")]


def test_a_file_whose_name_cannot_be_a_server_name_is_not_loaded_and_is_reported(tmp_path: Path):
    """The file name before ``.yaml`` becomes the server's name, which the views print and a command
    line takes; a name with a space or an ESC in it is neither printed nor loaded."""
    from compute import doctor

    (tmp_path / "read.yaml").write_text("scheduler: none\n")
    (tmp_path / "_kept-out.yaml").write_text("scheduler: none\n")
    (tmp_path / "two words.yaml").write_text("scheduler: none\n")
    (tmp_path / "red\x1b[31m.yaml").write_text("scheduler: none\n")
    assert [cfg.name for cfg in config.load_clusters(tmp_path)] == ["read"]
    findings = [f for f in doctor.check(tmp_path, TODAY).findings if f.code == "FILE_NOT_READ"]
    assert [f.message.split(" is not read")[0] for f in findings] == ["'red\\x1b[31m.yaml'", "two words.yaml"]
    assert all("\x1b" not in f.message for f in findings)


def test_a_key_with_a_control_character_is_quoted_in_its_message(tmp_path: Path):
    (tmp_path / "keys.yaml").write_text('scheduler: none\n"typo\\e[2J": 1\n')
    (cfg,) = config.load_clusters(tmp_path)
    assert [(p.code, p.message.split(":")[0]) for p in cfg.problems] == [("UNKNOWN_KEY", "'typo\\x1b[2J'")]


def test_a_parse_error_quotes_the_line_at_fault_without_its_control_characters(tmp_path: Path):
    """YAML accepts a bidirectional control written as it is, and the parser's error quotes the line."""
    (tmp_path / "x.yaml").write_text("scheduler: none\nlabel: [a‮b\n")
    (cfg,) = config.load_clusters(tmp_path)
    assert cfg.error and "a\\u202eb" in cfg.error and not config.has_control(cfg.error.replace("\n", ""))


@pytest.mark.parametrize(("value", "shown"), [("true", "True"), ("12", "12"), ("[a, b]", "['a', 'b']")])
def test_an_ssh_value_that_is_not_a_string_is_reported_and_the_name_is_the_alias(tmp_path: Path, value, shown):
    (tmp_path / "x.yaml").write_text(f"scheduler: none\nssh: {value}\n")
    (cfg,) = config.load_clusters(tmp_path)
    assert (cfg.error, cfg.ssh) == (None, "x")
    assert [(p.code, p.message) for p in cfg.problems] == [
        ("BAD_VALUE", f"ssh: {shown} is not a string (put it in quotes); read as unset")
    ]


#: Seven levels of ten aliases each: ten million items once loaded, from a file of a few hundred bytes.
ALIASED = "".join(f"{b}: &{b} [{', '.join([f'*{a}'] * 10)}]\n" for a, b in zip("abcdef", "bcdefg"))
ALIASED = "a: &a [x, x, x, x, x, x, x, x, x, x]\n" + ALIASED


@pytest.mark.parametrize(
    "line",
    [
        "node_overview: *g", "partitions: *g", "defaults: {partition: *g}", "ssh: *g", "scheduler: *g",
        "name: *g", "label: *g", "allocations: {a: {account: *g, pool: *g, ends: *g}}", "status: *g",
        "node_overview: [" + "p" * 5000 + "!]", "ssh: '" + "h" * 5000 + " x'", "name: " + "n" * 5000,
        "allocations: {a: {account: " + "9" * 3000 + "}}", "allocations: {a: {account: 'a b" + "c" * 5000 + "'}}",
    ],
    ids=lambda line: line[:40],
)  # fmt: skip
def test_a_message_quoting_an_unusable_value_is_one_short_line_and_an_aliased_value_is_not_walked(tmp_path: Path, line):
    """Every finding about the file is one line, and the value it quotes is cut to 80 characters: the
    messages below are their fixed text plus at most that. The file loads in well under a second, so
    the ten million items behind ``*g`` are not turned into text."""
    import time

    from compute import doctor

    (tmp_path / "x.yaml").write_text(ALIASED + line + "\n")
    started = time.monotonic()
    report = doctor.check(tmp_path, TODAY)
    assert time.monotonic() - started < 2
    messages = [f.message for f in report.findings if f.code != "UNKNOWN_KEY"]  # the keys `a` to `g` are unknown
    assert messages and all("\n" not in m and len(m) < 250 for m in messages), messages


def _placeholder_findings(tmp_path: Path, text: str) -> list[str]:
    from compute import doctor

    (tmp_path / "x.yaml").write_text(text)
    report = doctor.check(tmp_path, TODAY)
    found = [f for f in report.findings if f.code == "PLACEHOLDER"]
    assert all(f.level == doctor.HARD for f in found) and (report.exit_code == 2 or not found)
    return [f.message for f in found]


def test_an_unedited_template_is_a_hard_finding_for_each_placeholder_it_still_holds(tmp_path: Path):
    slurm = _placeholder_findings(tmp_path, config.EXAMPLES["slurm"])
    assert [m.split(":")[0] for m in slurm] == [
        "name",
        "ssh",
        "fs_root",
        "label",
        "allocations.<grant-name>",
        "allocations.<grant-name>.account",
        "allocations.<grant-name>.fs_root",
        "allocations.<other-grant>",
        "allocations.<other-grant>.account",
        "budget_cmd",
        "budget_probe",
    ]  # fmt: skip
    assert slurm[0] == "name: holds the placeholder <name> — replace it with your own value"
    assert (
        slurm[4]
        == "allocations.<grant-name>: the key itself holds the placeholder <grant-name> — replace it with your own value"
    )
    assert slurm[-1] == (
        "budget_probe: holds the placeholders <site-quota-tool>, <account-row-pattern> — replace them with your own values"
    )
    box = _placeholder_findings(tmp_path, config.EXAMPLES["box"])
    assert [m.split(":")[0] for m in box] == ["name", "ssh", "label"]


def test_a_placeholder_is_found_in_any_key_or_value_once_and_never_in_a_comment(tmp_path: Path):
    text = (
        "# fill in YOUR-PROJECT and <slurm-account> below\n"
        "scheduler: slurm\nfs_root: /p/YOUR-PROJECT-2  # YOUR-USER\n"
        "partitions: {YOUR-PARTITION: {qos: [normal, <slurm-account>]}}\n"
        "ref: &r 'account=YOUR-PROJECT'\nalso: [*r, *r]\n"
    )
    assert _placeholder_findings(tmp_path, text) == [
        "fs_root: holds the placeholder YOUR-PROJECT-2 — replace it with your own value",
        "partitions.YOUR-PARTITION: the key itself holds the placeholder YOUR-PARTITION — replace it with your own value",
        "partitions.YOUR-PARTITION.qos[1]: holds the placeholder <slurm-account> — replace it with your own value",
        "ref: holds the placeholder YOUR-PROJECT — replace it with your own value",
    ]


@pytest.mark.parametrize(
    "probe",
    [
        "myquota <input >/dev/null | awk '$2<$3 && $3>0 {print}'",
        "webquota --html | grep -o '<td>[0-9]*</td>'",
        "cat <<EOF\nx\nEOF",
        "awk 'NR>1 && $1<limit {print \"account=\" $1}' <file",
        "tool --user=your-user --project YOURPROJECT --tag MY-YOUR-X",
        "cmd <name >out",
    ],
)
def test_a_shell_line_with_angle_brackets_or_lookalike_words_is_not_a_placeholder(tmp_path: Path, probe):
    """``<`` and ``>`` are shell redirections and awk comparisons, and a probe may read a web page."""
    text = f"scheduler: slurm\nbudget_probe: {json.dumps(probe)}\nallocations:\n  g: {{account: acct-1}}\n"
    assert _placeholder_findings(tmp_path, text) == []
