"""``hpc add --from-skill PATH`` — importing a cluster from the cluster file of the job-submission skill.

The fixtures under ``tests/fixtures/skill/`` are invented sites, accounts and hostnames in the shape
of the skill's cluster files, so the suite does not depend on the skill being installed on the
machine that runs it. Between them they cover the four cases that make this mapping awkward:
an ssh_host that is already an alias, one that is an FQDN, one that needs a non-default port, and a
file where ``default_chdir``, ``partition_default`` and the whole ``internet`` block are missing or
null.

Nothing here reaches the network: the import is offline by construction, and the one test that
merges in a live probe hands ``map_skill`` a ``Detected`` directly.
"""

from datetime import date
from pathlib import Path

import pytest

from compute import add, cli, config, doctor, skillimport

SKILL = Path(__file__).parent / "fixtures" / "skill"
SSH_CONFIG = Path(__file__).parent / "fixtures" / "ssh" / "config"


@pytest.fixture
def stanzas() -> list[skillimport.SshStanza]:
    return skillimport.read_ssh_config(SSH_CONFIG)


@pytest.fixture(autouse=True)
def fixed_ssh_config(monkeypatch):
    """Every path that reads ~/.ssh/config on its own gets the fixture instead of this machine's."""
    monkeypatch.setattr(skillimport, "ssh_config_path", lambda: SSH_CONFIG)


def imported(fixture: str, **kwargs) -> skillimport.Mapped:
    return skillimport.map_skill(skillimport.read_skill(SKILL / fixture), **kwargs)


def yaml_of(fixture: str, **kwargs) -> str:
    return skillimport.generate_yaml(imported(fixture, **kwargs), today=date(2026, 8, 6))


def loaded(text: str, name: str, tmp_path: Path) -> config.ClusterConfig:
    (tmp_path / f"{name}.yaml").write_text(text)
    (cfg,) = [c for c in config.load_clusters(tmp_path) if c.name == name]
    return cfg


# --------------------------------------------------------------------------- reading the file
def test_the_skills_cluster_file_is_reduced_to_the_facts_this_tool_uses():
    skill = skillimport.read_skill(SKILL / "borealis.yaml")
    assert skill.name == "borealis"
    assert skill.account_default == "synth-dev-2026a01-042"
    assert skill.default_chdir == "/scratch/projects/{account}/"
    assert skill.internet_login is True and skill.internet_compute is True
    assert skill.quota_command.startswith("module load accountcheck")
    assert skill.quota_parser == "borealis_accountcheck" and skill.quota_unit == "billing-hours"
    assert list(skill.gpu_types) == ["main"]


def test_missing_and_null_keys_are_absences_not_crashes():
    """tundra has no internet block, no display_name, no GPU specs and a null ssh_port."""
    skill = skillimport.read_skill(SKILL / "tundra.yaml")
    assert skill.internet_login is None and skill.internet_compute is None
    assert skill.display_name is None and skill.ssh_port is None
    assert skill.gpu_types == {} and skill.account_alternatives == []
    assert skill.accounts == ["tun-2026-01"]


def test_a_file_with_no_slurm_markers_is_refused_with_a_reason():
    with pytest.raises(skillimport.SkillFileError) as exc:
        skillimport.read_skill(SKILL / "notacluster.yaml")
    assert "no SLURM markers" in str(exc.value) and "hpc example box" in str(exc.value)


def test_a_missing_file_and_a_non_mapping_are_both_reported(tmp_path):
    with pytest.raises(skillimport.SkillFileError, match="cannot read"):
        skillimport.read_skill(tmp_path / "nope.yaml")
    plain = tmp_path / "plain.yaml"
    plain.write_text("- just\n- a list\n")
    with pytest.raises(skillimport.SkillFileError, match="not a mapping"):
        skillimport.read_skill(plain)


def test_a_file_that_is_not_utf8_or_holds_an_impossible_date_raises_only_the_files_own_error(tmp_path):
    files = {"latin1.yaml": b"name: caf\xe9\naccount_default: a\n", "date.yaml": b"account_default: 2027-13-01\n"}
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)
        with pytest.raises(skillimport.SkillFileError):
            skillimport.read_skill(tmp_path / name)


def test_a_node_count_that_is_not_a_finite_number_counts_as_one_node():
    lines, total = skillimport._node_lines({"a": {"nodes": float("nan")}, "b": {"nodes": float("inf")}, "c": {"nodes": 3}})
    assert total == 5 and lines[0] == "# a: 1 node"


def test_a_partition_default_the_loader_would_refuse_is_dropped_with_a_note(stanzas, tmp_path):
    source = (SKILL / "borealis.yaml").read_text()
    assert "partition_default: main" in source
    (tmp_path / "borealis.yaml").write_text(source.replace("partition_default: main", 'partition_default: "@gpu"'))
    mapped = skillimport.map_skill(skillimport.read_skill(tmp_path / "borealis.yaml"), stanzas=stanzas)
    assert mapped.partition is None and any("'@gpu' dropped" in note for note in mapped.notes)


def test_doctor_reports_an_unreadable_cluster_file_of_the_skill_and_goes_on(tmp_path, monkeypatch):
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "one.yaml").write_bytes(b"name: one\naccount_default: caf\xe9\n")
    registry = tmp_path / "clusters"
    registry.mkdir()
    (registry / "one.yaml").write_text("name: one\nscheduler: slurm\nfs_root: /p\n")
    (registry / "two.yaml").write_text("name: two\nscheduler: slurm\nfs_root: ~/p\n")
    monkeypatch.setenv(skillimport.SKILL_ENV, str(skills))
    findings = [(f.code, f.cluster) for f in doctor.check(registry).findings]
    assert ("SKILL_UNREADABLE", "one") in findings and ("FS_ROOT_TILDE", "two") in findings


def test_a_file_with_no_name_needs_one_on_the_command_line(tmp_path):
    anonymous = tmp_path / "anon.yaml"
    anonymous.write_text("account_default: acct1\npartition_default: main\n")
    skill = skillimport.read_skill(anonymous)
    with pytest.raises(skillimport.SkillFileError, match="has no `name:`"):
        skillimport.map_skill(skill, stanzas=[])
    assert skillimport.map_skill(skill, name="given", stanzas=[]).name == "given"


# --------------------------------------------------------------------------- the mapping
def test_the_default_account_becomes_the_current_allocation(stanzas):
    mapped = imported("mesa.yaml", stanzas=stanzas)
    assert [a.account for a in mapped.allocations] == ["q900100", "q900200"]
    assert mapped.current_account == "q900100"
    assert [a.current for a in mapped.allocations] == [True, False]


def test_fs_root_comes_from_default_chdir_with_the_account_filled_in(stanzas):
    mapped = imported("borealis.yaml", stanzas=stanzas)
    assert mapped.fs_root == "/scratch/projects/synth-dev-2026a01-042"  # trailing slash dropped
    assert mapped.fs_root_from == "skill"


def test_each_account_gets_its_own_directory_only_when_they_actually_differ(stanzas):
    per_account = imported("mesa.yaml", stanzas=stanzas)  # default_chdir carries {account}
    assert [a.fs_root for a in per_account.allocations] == ["/project/home/q900100", "/project/home/q900200"]
    flat = skillimport.map_skill(
        skillimport.SkillCluster(path="x", name="flat", account_default="a1", default_chdir="/shared/work"),
        stanzas=[],
    )
    assert flat.fs_root == "/shared/work" and flat.allocations[0].fs_root is None


def test_a_null_default_chdir_leaves_a_commented_stub_and_no_finding(tmp_path, stanzas):
    text = yaml_of("caldera.yaml", stanzas=stanzas)
    assert "# fs_root: /absolute/path" in text
    assert "no usable `default_chdir`" in text
    cfg = loaded(text, "caldera", tmp_path)
    assert cfg.fs_root is None
    # fs_root is optional (no view reads it), so a file without one is complete.
    assert doctor.check(tmp_path).findings == []


def test_a_null_partition_default_omits_the_defaults_block(stanzas):
    assert "defaults:" not in yaml_of("caldera.yaml", stanzas=stanzas)
    assert "partition: main" in yaml_of("borealis.yaml", stanzas=stanzas)


def test_the_internet_block_is_carried_over_verbatim(stanzas, tmp_path):
    cfg = loaded(yaml_of("caldera.yaml", stanzas=stanzas), "caldera", tmp_path)
    assert cfg.internet_login is True
    text = yaml_of("tundra.yaml", stanzas=stanzas)
    assert "# internet:" in text and "TODO: the skill's cluster file has no `internet:` block." in text
    assert loaded(text, "tundra", tmp_path).internet_login is None


def test_quota_unit_is_a_comment_hint_never_a_written_unit(stanzas, tmp_path):
    text = yaml_of("borealis.yaml", stanzas=stanzas)
    assert "quota_unit: 'billing-hours'" in text
    assert "units: billing-hours" not in text  # not even commented: it has not been checked here
    assert loaded(text, "borealis", tmp_path).allocations["synth-dev-2026a01-042"].units is None


def test_the_budget_stub_carries_the_skills_command_and_parser(stanzas):
    text = yaml_of("mesa.yaml", stanzas=stanzas)
    assert '#   quota_command: "myquota"' in text
    assert "#   quota_parser:  mesa_myquota" in text
    assert "what its parser function reads off it" in text
    assert "budget_probe: >-" in text and "\nbudget_probe:" not in text  # stub only, never enabled


def test_a_site_with_no_quota_tool_says_so_instead_of_inventing_one(stanzas):
    text = yaml_of("caldera.yaml", stanzas=stanzas)
    assert "quota_command: null" in text and "fairshare" in text
    assert "\nbudget_probe:" not in text


def test_the_keys_only_the_skill_reads_are_named_not_silently_dropped(stanzas):
    mapped = imported("borealis.yaml", stanzas=stanzas)
    assert "billing" in mapped.ignored_keys and "notes" in mapped.ignored_keys
    assert "wallclock_max_hours" in mapped.ignored_keys and "qos_default" in mapped.ignored_keys
    for consumed in ("name", "ssh_host", "account_default", "default_chdir", "internet", "gpu_types_per_node"):
        assert consumed not in mapped.ignored_keys


def test_the_node_reference_is_rendered_and_the_table_is_only_suggested(stanzas, tmp_path):
    small = yaml_of("borealis.yaml", stanzas=stanzas)
    assert "# main: 2 nodes, 8x H200 141 GB, 224 threads/node" in small
    assert "# node_overview: [main]" in small and "\nnode_overview:" not in small
    assert loaded(small, "borealis", tmp_path).node_overview is None  # opt-in, still off

    big = yaml_of("mesa.yaml", stanzas=stanzas)
    assert "# gpu: 200 nodes, 4x A100 40 GB" in big
    assert "node_overview" not in big  # 200 nodes is other people's hardware

    # caldera's entries are named machines with no `nodes:` key — each one counts as a node.
    assert imported("caldera.yaml", stanzas=stanzas).total_nodes == 3


def test_display_name_is_offered_as_a_commented_label(stanzas, tmp_path):
    text = yaml_of("borealis.yaml", stanzas=stanzas)
    assert '# label: "Borealis GPU (SynthHPC)"' in text
    assert loaded(text, "borealis", tmp_path).label is None


# --------------------------------------------------------------------------- ssh
def test_an_alias_style_ssh_host_is_imported_as_is(stanzas):
    mapped = imported("borealis.yaml", stanzas=stanzas)
    assert mapped.ssh == "borealis" and mapped.ssh_todo is None
    assert any("Host block" in n for n in mapped.notes)


def test_an_fqdn_is_replaced_by_the_alias_that_already_points_at_it(stanzas):
    mapped = imported("caldera.yaml", stanzas=stanzas)
    assert mapped.ssh == "caldera-alias" and mapped.ssh_todo is None
    assert any("HostName of the `caldera-alias` block" in n for n in mapped.notes)


def test_an_fqdn_with_no_alias_is_emitted_with_a_todo(stanzas):
    mapped = imported("caldera.yaml", stanzas=[])  # this machine defines nothing
    assert mapped.ssh == "login01.caldera.example.org"
    assert mapped.ssh_todo and "FQDN" in mapped.ssh_todo
    assert "TODO: this is not usable as written" in skillimport.generate_yaml(mapped)


def test_a_non_default_port_cannot_be_carried_by_an_ssh_string(stanzas):
    mapped = imported("mesa.yaml", stanzas=stanzas)  # ssh_port 8822, no `Host mesa` here
    assert mapped.ssh == "mesa"
    assert mapped.ssh_todo and "8822" in mapped.ssh_todo


def test_a_known_alias_that_already_carries_the_port_is_not_flagged():
    stanzas = [skillimport.SshStanza(alias="mesa", hostname="login.mesa.example.lu", port=8822)]
    assert imported("mesa.yaml", stanzas=stanzas).ssh_todo is None


def test_an_explicit_ssh_alias_always_wins(stanzas):
    mapped = imported("caldera.yaml", ssh_override="my-alias", stanzas=stanzas)
    assert mapped.ssh == "my-alias" and mapped.ssh_todo is None


@pytest.mark.parametrize(
    ("ssh_host", "ssh_config"),
    [
        ("'login node'", ""),
        ("'-oProxyCommand=x'", ""),
        ('"bo\\e[31mrealis.example"', ""),
        ("login.x.example", "Host my+alias\n  HostName login.x.example\n"),
    ],
    ids=["space", "option", "escape", "alias-from-ssh-config"],
)
def test_an_ssh_target_that_cannot_be_an_alias_is_replaced_by_the_name_with_a_todo(tmp_path, ssh_host, ssh_config):
    """The loader refuses a file whose alias is outside its alphabet, so the import writes the server's
    name instead and says so; the file it writes loads."""
    (tmp_path / "config").write_text(ssh_config)
    source = (SKILL / "borealis.yaml").read_text()
    (tmp_path / "borealis.yaml").write_text(source.replace("ssh_host: borealis", f"ssh_host: {ssh_host}"))
    stanzas = skillimport.read_ssh_config(tmp_path / "config")
    mapped = skillimport.map_skill(skillimport.read_skill(tmp_path / "borealis.yaml"), stanzas=stanzas)
    assert mapped.ssh == "borealis" and mapped.notes == []
    assert "cannot be an ssh alias here" in mapped.ssh_todo and "add a Host block named borealis" in mapped.ssh_todo
    assert not config.has_control(mapped.ssh_todo)
    text = skillimport.generate_yaml(mapped)
    assert "ssh: borealis  " in text and "TODO" in text.split("ssh: borealis", 1)[1].splitlines()[0]
    registry = tmp_path / "clusters"
    registry.mkdir()
    cfg = loaded(text, "borealis", registry)
    assert (cfg.error, cfg.ssh) == (None, "borealis")


def test_no_key_or_value_of_the_skills_file_prints_a_control_character(tmp_path, monkeypatch, capsys):
    """An ESC or a bidirectional control in the skill's cluster file reaches neither the import's output,
    nor its drift check, nor ``hpc doctor``'s notes: each is printed as its escape."""
    esc, bidi = "\\e[2J", "\\u202E"
    source = (SKILL / "borealis.yaml").read_text()
    hostile = (
        source.replace("ssh_host: borealis", f'ssh_host: "bo{esc}realis.example"')
        .replace('default_chdir: "/scratch/projects/{account}/"', f'default_chdir: "/s{esc}/p{bidi}"')
        .replace('display_name: "Borealis GPU (SynthHPC)"', f'display_name: "B{esc}"')
        + f'"key{esc}": 1\n"k{bidi}ey": 2\n'
    )
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "borealis.yaml").write_text(hostile)
    registry = tmp_path / "clusters"
    registry.mkdir()
    monkeypatch.setenv(config.CONFIG_ENV, str(registry))
    monkeypatch.setenv(skillimport.SKILL_ENV, str(skills))

    def printed() -> str:
        out = capsys.readouterr()
        return out.out + out.err

    assert cli.main(["add", "--from-skill", str(skills / "borealis.yaml")]) == 2  # the escaped fs_root is reported
    first = printed()
    (registry / "borealis.yaml").write_text("name: borealis\nssh: borealis\nfs_root: /other\n")
    assert cli.main(["add", "--from-skill", str(skills / "borealis.yaml")]) == 2  # the drift check
    second = printed()
    assert "differs: fs_root — skill '/s\\x1b[2J/p\\u202e' · hpc /other" in second
    notes = [f.message for f in doctor.check(registry).findings if f.code == "SKILL_DRIFT"]
    assert notes and any("/s\\x1b[2J/p\\u202e" in note for note in notes)
    assert "'key\\x1b[2J'" in first and "warning: ssh — " in first
    assert [text for text in (first, second, *notes) if config.has_control(text.replace("\n", ""))] == []


def test_the_ssh_config_reader_ignores_wildcards_and_match_blocks_and_survives_absence(tmp_path):
    stanzas = skillimport.read_ssh_config(SSH_CONFIG)
    assert [s.alias for s in stanzas] == ["borealis", "caldera-alias", "tundra"]
    assert skillimport.alias_named(stanzas, "borealis").port == 22
    assert skillimport.alias_named(stanzas, "tundra").hostname == "login.tundra.example"  # `Hostname` too
    assert skillimport.read_ssh_config(tmp_path / "no-such-config") == []


# --------------------------------------------------------------------------- the generated file
def test_the_generated_yaml_matches_the_golden(stanzas):
    assert yaml_of("borealis.yaml", stanzas=stanzas) == BOREALIS_GOLDEN


def test_the_generated_yaml_loads_back_as_the_cluster_it_describes(tmp_path, stanzas):
    cfg = loaded(yaml_of("borealis.yaml", stanzas=stanzas), "borealis", tmp_path)
    assert cfg.name == "borealis" and cfg.ssh == "borealis"
    assert cfg.kind.value == "slurm"
    assert cfg.fs_root == "/scratch/projects/synth-dev-2026a01-042"
    assert cfg.default_partition == "main"
    assert cfg.internet_login is True
    assert list(cfg.allocations) == ["synth-dev-2026a01-042"]
    assert config.select_allocation(cfg).name == "synth-dev-2026a01-042"
    assert cfg.budget_probe is None  # a probe is never guessed
    assert cfg.ignored_keys == []  # nothing written is a key this tool does not read
    assert doctor.check(tmp_path).findings == []


def test_a_multi_account_import_still_names_exactly_one_current(tmp_path, stanzas):
    cfg = loaded(yaml_of("caldera.yaml", stanzas=stanzas), "caldera", tmp_path)
    assert sorted(cfg.allocations) == ["cald-general", "cald-group", "cald-guests"]
    assert config.select_allocation(cfg).name == "cald-general"


# --------------------------------------------------------------------------- merging in a live probe
def test_the_skill_wins_on_fs_root_and_the_disagreement_is_printed(stanzas):
    """The trap this rule exists for: $HOME is real but quota-boxed; the work lives elsewhere."""
    det = add.Detected(home="/home/user1", partitions=["main"], default_partition="main", accounts=["synth-dev-2026a01-042"])
    mapped = imported("borealis.yaml", det=det, stanzas=stanzas)
    assert mapped.fs_root == "/scratch/projects/synth-dev-2026a01-042" and mapped.fs_root_from == "skill"
    assert any(line.startswith("differs: fs_root") and "kept skill" in line for line in mapped.differences)


def test_the_probe_fills_in_what_the_skills_file_leaves_null(stanzas):
    det = add.Detected(home="/srv/home/user1", partitions=["p_general"], default_partition="p_general")
    mapped = imported("caldera.yaml", det=det, stanzas=stanzas)
    assert mapped.fs_root == "/srv/home/user1" and mapped.fs_root_from == "probe"
    assert mapped.partition == "p_general" and mapped.partition_from == "probe"
    assert mapped.differences == []  # filling a hole is not a disagreement
    assert any("no default_chdir" in n for n in mapped.notes)


def test_an_account_only_the_probe_knows_about_is_added_and_reported(stanzas):
    det = add.Detected(home="/scratch", accounts=["q900100", "q900200", "q900300"])
    mapped = imported("mesa.yaml", det=det, stanzas=stanzas)
    assert [a.account for a in mapped.allocations] == ["q900100", "q900200", "q900300"]
    assert mapped.allocations[-1].note and not mapped.allocations[-1].current
    assert any("added q900300" in line for line in mapped.differences)


def test_an_account_only_the_skills_file_knows_about_is_kept_and_reported(stanzas):
    det = add.Detected(home="/scratch", accounts=["q900100"])
    mapped = imported("mesa.yaml", det=det, stanzas=stanzas)
    assert [a.account for a in mapped.allocations] == ["q900100", "q900200"]
    assert any("q900200" in line and "probe does not" in line for line in mapped.differences)


def test_a_partition_disagreement_keeps_the_skills_answer(stanzas):
    det = add.Detected(home="/scratch", default_partition="somethingelse", partitions=["somethingelse"])
    mapped = imported("mesa.yaml", det=det, stanzas=stanzas)
    assert mapped.partition == "gpu"
    assert any("differs: defaults.partition" in line for line in mapped.differences)


# --------------------------------------------------------------------------- drift
def test_drift_reports_nothing_when_the_two_registries_agree(tmp_path, stanzas):
    mapped = imported("borealis.yaml", stanzas=stanzas)
    (tmp_path / "borealis.yaml").write_text(skillimport.generate_yaml(mapped))
    (cfg,) = config.load_clusters(tmp_path)
    report = skillimport.drift(mapped, cfg)
    assert report.rows == [] and report.exit_code == 0


def test_drift_names_the_fields_that_no_longer_match(tmp_path, stanzas):
    mapped = imported("borealis.yaml", stanzas=stanzas)
    (tmp_path / "borealis.yaml").write_text(
        "name: borealis\nssh: borealis-old\nfs_root: /scratch/projects/other\n"
        "defaults: {partition: main}\ninternet: {login: true, compute: true}\n"
        "allocations:\n  grant:\n    account: synth-dev-2026a01-042\n    current: true\n"
    )
    (cfg,) = config.load_clusters(tmp_path)
    report = skillimport.drift(mapped, cfg)
    assert [row.field for row in report.rows] == ["ssh", "fs_root"]
    assert report.rows[0].line() == "differs: ssh — skill borealis · hpc borealis-old"
    assert report.exit_code == 2


def test_an_unrecorded_air_gap_is_drift(tmp_path, stanzas):
    """The skill's cluster file knowing about an air gap that this tool's file does not is worth a line:
    a job written as if the node had internet fails there, and only one of the two files says so."""
    mapped = imported("borealis.yaml", stanzas=stanzas)
    (tmp_path / "borealis.yaml").write_text(
        "name: borealis\nssh: borealis\nfs_root: /scratch/projects/synth-dev-2026a01-042\n"
        "defaults: {partition: main}\ninternet: {login: true}\n"
        "allocations:\n  grant:\n    account: synth-dev-2026a01-042\n    current: true\n"
    )
    (cfg,) = config.load_clusters(tmp_path)
    report = skillimport.drift(mapped, cfg)
    assert [row.field for row in report.rows] == ["internet.compute"]
    assert report.exit_code == 2


def test_a_field_the_skills_file_is_silent_about_is_not_drift(tmp_path, stanzas):
    """caldera has no default_chdir and no partition_default; a cluster file of this tool filled in by hand has both."""
    mapped = imported("caldera.yaml", stanzas=stanzas)
    (tmp_path / "caldera.yaml").write_text(
        "name: caldera\nssh: caldera-alias\nfs_root: /srv/home/user1\ndefaults: {partition: p_gpu}\n"
        "internet: {login: true, compute: true}\n"
        "allocations:\n  g:\n    account: cald-general\n    current: true\n"
        "  b:\n    account: cald-group\n  c:\n    account: cald-guests\n"
    )
    (cfg,) = config.load_clusters(tmp_path)
    report = skillimport.drift(mapped, cfg)
    assert report.rows == []
    assert "fs_root" in report.silent and "defaults.partition" in report.silent


# --------------------------------------------------------------------------- the command
def test_the_command_imports_offline_and_takes_its_name_from_the_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path))
    assert cli.main(["add", "--from-skill", str(SKILL / "borealis.yaml")]) == 0
    out = capsys.readouterr().out
    assert "keys only the job-submission skill reads, ignored here: " in out and "billing" in out
    assert (tmp_path / "borealis.yaml").is_file()
    assert "doctor: ✓ no findings" in out


def test_the_command_exits_2_when_doctor_reports_the_imported_file(tmp_path, monkeypatch, capsys):
    registry = tmp_path / "clusters"
    registry.mkdir()
    monkeypatch.setenv(config.CONFIG_ENV, str(registry))
    source = (SKILL / "borealis.yaml").read_text()
    assert 'default_chdir: "/scratch/projects/{account}/"' in source
    skill_dir = tmp_path / "skill"
    skill_dir.mkdir()
    # A working directory with a tilde is imported as written, and SLURM would not expand it.
    (skill_dir / "borealis.yaml").write_text(source.replace('"/scratch/projects/{account}/"', '"~/projects/{account}/"'))
    assert cli.main(["add", "--from-skill", str(skill_dir / "borealis.yaml")]) == 2
    assert "a tilde fs_root on a SLURM cluster" in capsys.readouterr().out


def test_a_file_imported_without_fs_root_is_not_a_finding(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path))
    assert cli.main(["add", "--from-skill", str(SKILL / "caldera.yaml")]) == 0
    assert "doctor: ✓ no findings" in capsys.readouterr().out


def test_an_existing_file_becomes_a_drift_check_and_is_never_touched(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path))
    original = "name: borealis\nssh: borealis-old\n# hand-written, with a budget_probe someone worked out\n"
    (tmp_path / "borealis.yaml").write_text(original)

    assert cli.main(["add", "--from-skill", str(SKILL / "borealis.yaml")]) == 2
    assert (tmp_path / "borealis.yaml").read_text() == original
    out = capsys.readouterr().out
    assert "drift check against" in out
    assert "differs: ssh — skill borealis · hpc borealis-old" in out


def test_an_existing_file_that_declares_another_name_is_compared_by_its_path(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path))
    (tmp_path / "borealis.yaml").write_text("name: aurora\nssh: borealis\n")
    assert cli.main(["add", "--from-skill", str(SKILL / "borealis.yaml")]) == 2
    out = capsys.readouterr().out
    assert "differs: name — skill borealis · hpc aurora" in out


def test_a_name_that_cannot_be_a_file_name_is_refused_from_the_command_line_or_the_file(tmp_path, monkeypatch, capsys):
    registry = tmp_path / "clusters"
    registry.mkdir()
    monkeypatch.setenv(config.CONFIG_ENV, str(registry))
    assert cli.main(["add", str(tmp_path / "abs" / "x"), "--from-skill", str(SKILL / "borealis.yaml")]) == 1
    assert "cannot be a server name" in capsys.readouterr().err
    escaping = tmp_path / "escaping.yaml"
    escaping.write_text((SKILL / "borealis.yaml").read_text().replace("name: borealis", "name: ../escaped", 1))
    assert "name: ../escaped" in escaping.read_text()
    assert cli.main(["add", "--from-skill", str(escaping)]) == 1
    assert "cannot be a server name" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["clusters", "escaping.yaml"]


def test_force_overwrites_the_existing_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path))
    (tmp_path / "borealis.yaml").write_text("name: borealis\nssh: borealis-old\n")
    assert cli.main(["add", "--from-skill", str(SKILL / "borealis.yaml"), "--force"]) == 0
    text = (tmp_path / "borealis.yaml").read_text()
    assert "ssh: borealis\n" in text and "borealis-old" not in text
    assert "overwrote" in capsys.readouterr().out


def test_the_name_positional_still_wins_over_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path))
    assert cli.main(["add", "north", "--from-skill", str(SKILL / "borealis.yaml")]) == 0
    assert (tmp_path / "north.yaml").is_file()
    assert "name: north" in (tmp_path / "north.yaml").read_text()


def test_add_without_a_name_and_without_a_file_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["add"])
    assert stopped.value.code == 2
    assert "a NAME is needed" in capsys.readouterr().err


def test_a_file_that_is_not_a_cluster_fails_before_anything_is_written(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path))
    assert cli.main(["add", "--from-skill", str(SKILL / "notacluster.yaml")]) == 1
    assert "no SLURM markers" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


BOREALIS_GOLDEN = """\
# borealis — written by `hpc add --from-skill` on 2026-08-06, imported from the cluster
# file of the `slurm-experiments` skill at {source}.
# That file is written for submitting jobs (billing weights, wallclock caps, QOS rules, node specs);
# only the facts this read-only tool can act on were taken. Everything commented out needs a human.
# `hpc doctor` validates this file offline and names the exact key at fault.
name: borealis
scheduler: slurm
ssh: borealis
# label: "Borealis GPU (SynthHPC)"  # `display_name` there — uncomment to show it instead of the name

# From `default_chdir` in the skill's cluster file, with {{account}} resolved. This is where work
# actually happens on this cluster, which is not always $HOME — a home directory under a
# small quota with the real project directory elsewhere is the normal case, so a probed
# $HOME would be the wrong answer here even though it is a real path.
# SLURM does not expand '~' in #SBATCH --output, so this must stay an absolute path.
fs_root: /scratch/projects/synth-dev-2026a01-042

internet:
  login: true                 # can the login node reach the internet?
  compute: true               # and the compute nodes at job runtime?

allocations:
  synth-dev-2026a01-042:
    account: synth-dev-2026a01-042
    fs_root: /scratch/projects/synth-dev-2026a01-042  # default_chdir, resolved for this account
    current: true             # `account_default` in the skill's cluster file
    # units: node-h           # TODO: the skill's cluster file says quota_unit: 'billing-hours' —
    #                         #       confirm it against the budget probe before writing it.
    # limit: 1000             # TODO: the grant's ceiling, from the grant letter — the
    #                         #       skill's cluster file does not carry one.
    # ends: 2027-07-31        # TODO: omit while the end date is not confirmed —
    #                         #       never guess one.
    # resets: monthly         # TODO: only when `limit` is refilled every month

defaults:
  partition: main             # from the skill's cluster file; scope for `hpc nodes <name>`

# The budget probe cannot be imported: the job-submission skill runs a site command and hands the
# output to a named bash function, while this tool needs one shell line printing the contract
# below. Start from the skill's command, and from what its parser function reads off it:
#   quota_command: "module load accountcheck && accountcheck {{account}} --json"
#   quota_parser:  borealis_accountcheck
# The contract: it runs over ssh exactly as written, once per cluster, and prints one line per account:
#   account=<name> used=<n> [limit=<n>] [unit=<s>]  (metered)  |  account=<name> fairshare=<0..1>
# Lines join to `allocations:` by exact account match; a line's limit=/unit= beat the YAML values.
# A listed account with no line is an error, unless the probe prints the `account=* used=0`
# sentinel (for tools that omit rows for unused accounts). A needed account argument is written
# literally — the allocations above name it. See `hpc example slurm` for the worked example.
# budget_cmd: "COLUMNS=200 <site-quota-tool>"     # fallback when no probe is written: its last numeric line is shown
# budget_probe: >-
#   <site-quota-tool> 2>/dev/null | awk '/^<account-row>/ {{printf "account=%s used=%s limit=%s\\n", $1, $2, $3}}'

# accounting: "how time is billed here — the skill's cluster file knows (TRES weights, node-exclusive
#   partitions); it is one human sentence and is not machine-translated."

# --- node reference (imported from `gpu_types_per_node` in the skill's cluster file) --------
# main: 2 nodes, 8x H200 141 GB, 224 threads/node, 2015 G RAM/node, owner shared
#   gpu[1-2]; OverSubscribe=FORCE:4
#
# 2 node(s) in total — few enough that 'is the hardware busy right now' has an
# actionable answer, so a per-node table would be worth having here. It stays a suggestion:
# uncomment it once this is a cluster you want to watch node by node.
# node_overview: [main]
""".format(source=SKILL / "borealis.yaml")


def test_the_skill_directory_is_found_in_both_install_layouts(tmp_path, monkeypatch):
    monkeypatch.delenv(skillimport.SKILL_ENV, raising=False)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    assert skillimport.skill_dir() is None
    standalone = tmp_path / "skills" / "slurm-experiments" / "resources" / "clusters"
    standalone.mkdir(parents=True)
    assert skillimport.skill_dir() == standalone
    # Installed from the hpc-experiments repository, the skill sits one level down and wins.
    plugin = tmp_path / "skills" / "hpc-experiments" / "skills" / "slurm-experiments" / "resources" / "clusters"
    plugin.mkdir(parents=True)
    assert skillimport.skill_dir() == plugin
    monkeypatch.setenv(skillimport.SKILL_ENV, str(tmp_path / "missing"))
    assert skillimport.skill_dir() is None
