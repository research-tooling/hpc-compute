"""What the commands show, and the errors they give, for registries the fixture fleet does not cover:
an empty one, a server named under the wrong command, servers removed after the cache was written."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from conftest import FakeFleet

from compute import add, cache, cli, config, doctor
from compute.model import Budget, BudgetKind, FleetSnapshot, Kind, ServerSnapshot
from compute.probes import ssh
from compute.render import html


@pytest.fixture
def registry(tmp_path, monkeypatch):
    directory = tmp_path / "clusters"
    directory.mkdir()
    monkeypatch.setenv(config.CONFIG_ENV, str(directory))
    monkeypatch.setenv(html.DATA_ENV, str(tmp_path / "data"))
    return directory


def test_nodes_with_an_empty_registry_is_the_same_error_as_every_other_probing_command(registry, capsys):
    for argv in (["nodes"], ["jobs"]):
        assert cli.main(argv) == 1
        assert "no servers configured" in capsys.readouterr().err


def test_a_server_named_under_a_command_for_the_other_kind_is_an_error(registry, capsys):
    (registry / "c1.yaml").write_text("name: c1\nscheduler: slurm\n")
    (registry / "b1.yaml").write_text("name: b1\nscheduler: none\n")
    assert cli.main(["gpus", "c1"]) == 1  # before any ssh: the suite's network guard would fail the probe
    assert "c1 is a SLURM cluster, and `hpc gpus` covers workstations only" in capsys.readouterr().err
    assert cli.main(["nodes", "b1", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "wrong_kind"


def _cache_with_a_removed_server() -> None:
    long_ago = datetime.now(timezone.utc) - timedelta(days=2)
    cache.write(
        FleetSnapshot(
            generated_at=long_ago,
            servers=[
                ServerSnapshot(name="kept", kind=Kind.BOX, reachable=True, probed_at=long_ago),
                ServerSnapshot(name="removed", kind=Kind.BOX, reachable=True, probed_at=long_ago),
            ],
        )
    )


def test_hpc_html_publishes_only_configured_servers_from_the_cache(registry, tmp_path, monkeypatch, capsys):
    (registry / "kept.yaml").write_text("name: kept\nscheduler: none\n")
    _cache_with_a_removed_server()
    page = tmp_path / "page.html"
    assert cli.main(["html", "--cached", "-o", str(page)]) == 0
    assert "kept" in page.read_text() and "removed" not in page.read_text()

    # Nothing answers: the page falls back to the cache, still without the removed server.
    monkeypatch.setattr(ssh, "run", lambda alias, command, **kwargs: ssh.ProbeResult(rc=255, stderr="refused\n"))
    assert cli.main(["html", "-o", str(page)]) == 0
    assert "publishing the previous snapshot" in capsys.readouterr().err
    assert "kept" in page.read_text() and "removed" not in page.read_text()
    assert {s.name for s in cache.load_cache().servers} == {"kept", "removed"}  # the file itself keeps both


def test_the_inventory_shows_a_limit_written_without_units(registry, capsys):
    (registry / "c1.yaml").write_text("name: c1\nfs_root: /p\nallocations:\n  g: {account: a1, limit: 1000, current: true}\n")
    cli._print_inventory(doctor.check(registry))
    row = next(line for line in capsys.readouterr().out.splitlines() if " g " in line)
    assert "1000" in row and "no limit" not in row


def test_doctor_json_is_one_document_even_when_the_report_cannot_be_written(registry, monkeypatch, capsys):
    monkeypatch.setattr(doctor.DoctorReport, "to_json", lambda self: {"clusters": [object()]})
    assert cli.main(["doctor", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "internal"


# --------------------------------------------------------------------------- doctor --probe
def test_doctor_probe_grades_a_cluster_without_a_budget_probe_none_and_a_pooled_grant_ok(
    registry, fixture_dir, probe_text, monkeypatch, capsys
):
    (registry / "plain.yaml").write_text("name: plain\nscheduler: slurm\n")
    (registry / "musica-inn.yaml").write_text((fixture_dir / "musica-inn.yaml").read_text())
    fleet = FakeFleet(probe_text, {("inn-musica", "budget"): "budget/musica-inn_probe.txt"})
    monkeypatch.setattr(ssh, "run", fleet.run)
    code = cli.main(["doctor", "--probe", "--json"])
    doc = json.loads(capsys.readouterr().out)
    grades = {row["server"]: row["grade"] for row in doc["probe"]}
    assert grades == {"plain": "none", "musica-inn": "ok"}
    assert not any(alias == "plain" for alias, _command in fleet.calls)  # nothing to ask, so no login
    assert doc["exit_code"] == code == doctor.check(registry).exit_code  # the probe adds no failure


def test_doctor_probe_json_carries_the_exit_status_of_the_process(registry, probe_text, monkeypatch, capsys):
    (registry / "c1.yaml").write_text("name: c1\nscheduler: slurm\nbudget_probe: myquota\n")
    assert doctor.check(registry).exit_code == 0
    monkeypatch.setattr(ssh, "run", FakeFleet(probe_text, {}).run)  # c1 does not answer
    code = cli.main(["doctor", "--probe", "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert code == 2 and doc["exit_code"] == 2 and doc["probe"][0]["grade"] == "unreachable"


# --------------------------------------------------------------------------- text from files
def test_the_inventory_prints_no_control_character_and_lists_a_typo_only_as_a_finding(registry, capsys):
    (registry / "c1.yaml").write_text(
        'name: c1\nscheduler: slurm\ncuda_module: cuda/12\nmodulse: x\n"\\e[31mRED\\e[0m": 1\n"k\\u202eey": 2\n'
    )
    assert cli.main(["doctor", "--color", "never"]) == 2
    out = capsys.readouterr().out
    assert not any(config.has_control(line) for line in out.splitlines())
    ignored = next(line for line in out.splitlines() if "ignored here" in line)
    assert ignored.strip() == "· keys only the job-submission skill reads, ignored here: cuda_module"
    assert "modulse: unknown key" in out and "c1  slurm" in out


def test_the_inventory_names_a_server_without_a_scheduler_a_workstation(registry, capsys):
    (registry / "b1.yaml").write_text("name: b1\nscheduler: none\n")
    cli._print_inventory(doctor.check(registry))
    assert "b1  workstation" in capsys.readouterr().out


# --------------------------------------------------------------------------- hpc add
def test_add_refuses_a_name_another_cluster_file_declares_before_probing(registry, monkeypatch, capsys):
    (registry / "other.yaml").write_text("name: c9\nscheduler: slurm\n")
    monkeypatch.setattr(add, "target_dir", lambda: registry)
    assert cli.main(["add", "c9"]) == 1  # the suite's network guard fails any ssh call
    err = capsys.readouterr().err
    assert "other.yaml already declares a server named 'c9'" in err
    assert not (registry / "c9.yaml").exists()
    skill = Path(__file__).parent / "fixtures" / "skill" / "borealis.yaml"
    assert cli.main(["add", "c9", "--from-skill", str(skill)]) == 1
    assert "already declares" in capsys.readouterr().err and not (registry / "c9.yaml").exists()


def test_add_without_a_name_is_a_usage_error(registry, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["add"])
    assert exit_info.value.code == 2
    assert "usage: hpc add" in capsys.readouterr().err


# --------------------------------------------------------------------------- hpc html
def test_html_refuses_a_page_path_ending_in_txt_before_writing_anything(registry, tmp_path, capsys):
    (registry / "kept.yaml").write_text("name: kept\nscheduler: none\n")
    _cache_with_a_removed_server()
    page = tmp_path / "page.txt"
    page.write_text("mine")
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["html", "--cached", "-o", str(page)])
    assert exit_info.value.code == 2 and "cannot end in .txt" in capsys.readouterr().err
    assert page.read_text() == "mine"
    with pytest.raises(ValueError):
        html.write(cache.load_cache(), tmp_path / "other.TXT")


# --------------------------------------------------------------------------- the cache file
@pytest.mark.parametrize(
    "content", ["", '{"schema_version": 3, "servers": [', '{"schema_version": 1, "servers": []}', "[1, 2]"]
)
def test_a_cache_file_this_version_cannot_read_is_reported_as_that(registry, capsys, content):
    (registry / "kept.yaml").write_text("name: kept\nscheduler: none\n")
    cache.cache_path().parent.mkdir(parents=True, exist_ok=True)
    cache.cache_path().write_text(content)
    expected = f"the cache file {cache.cache_path()} cannot be read by this version; run `hpc` to write a new one"
    for argv in (["--cached"], ["jobs", "--cached"], ["html", "--cached"]):
        assert cli.main(argv) == 1
        assert capsys.readouterr().err == f"error: {expected}\n"
    assert cli.main(["--cached", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["error"] == {"code": "cache_unreadable", "message": expected}


def test_a_missing_cache_file_is_still_no_snapshot_yet(registry, capsys):
    (registry / "kept.yaml").write_text("name: kept\nscheduler: none\n")
    assert cli.main(["--cached"]) == 1
    assert "no cached snapshot yet" in capsys.readouterr().err


# --------------------------------------------------------------------------- hpc nodes
def test_nodes_for_a_cluster_without_node_overview_points_at_all_partitions(registry, capsys):
    (registry / "c1.yaml").write_text("name: c1\nscheduler: slurm\n")
    assert cli.main(["nodes", "c1"]) == 0  # before any ssh: the suite's network guard would fail the probe
    err = capsys.readouterr().err
    assert "c1 has no `node_overview:`" in err and "`hpc nodes c1 --all-partitions`" in err
    assert cli.main(["nodes", "c1", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "no_node_overview"


# --------------------------------------------------------------------------- hpc budget --account
def _two_cluster_cache() -> None:
    now = datetime.now(timezone.utc)
    quota = Budget(BudgetKind.QUOTA, grant="g", account="proj-1", used=10.0, limit=1000.0, unit="node-h")
    cache.write(
        FleetSnapshot(
            generated_at=now,
            servers=[
                ServerSnapshot(name="c1", kind=Kind.SLURM, reachable=True, probed_at=now, budgets=[quota]),
                ServerSnapshot(name="c2", kind=Kind.SLURM, reachable=False, probed_at=now, error="refused", budgets=[]),
                ServerSnapshot(name="c3", kind=Kind.SLURM, reachable=True, probed_at=now, budgets=[Budget()]),
            ],
        )
    )


def test_budget_account_counts_and_judges_only_the_servers_it_shows(registry, capsys):
    for name in ("c1", "c2"):
        (registry / f"{name}.yaml").write_text(f"name: {name}\nscheduler: slurm\n")
    (registry / "c3.yaml").write_text("name: c3\nscheduler: slurm\nallocations:\n  late: {account: proj-2, current: true}\n")
    _two_cluster_cache()
    assert cli.main(["budget", "--cached", "--strict", "--account", "proj-1", "--color", "never"]) == 0
    assert capsys.readouterr().out.splitlines()[0].endswith(" · 1 server(s)")
    assert cli.main(["budget", "--cached", "--strict", "--account", "proj-1", "--json"]) == 0
    assert [s["name"] for s in json.loads(capsys.readouterr().out)["servers"]] == ["c1"]

    # Declared in a cluster file, with no budget row for it yet: found, in the text and the document.
    assert cli.main(["budget", "--cached", "--account", "proj-2", "--color", "never"]) == 0
    row = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("c3"))
    assert " late " in row
    assert cli.main(["budget", "--cached", "--account", "proj-2", "--json"]) == 0
    budgets = json.loads(capsys.readouterr().out)["servers"][0]["budgets"]
    assert [(b["grant"], b["account"]) for b in budgets] == [("late", "proj-2")]

    # Unknown: the same error and exit status with and without --json, naming the registry's accounts.
    assert cli.main(["budget", "--cached", "--account", "nope"]) == 1
    assert "known accounts: proj-1, proj-2" in capsys.readouterr().err
    assert cli.main(["budget", "--cached", "--account", "nope", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "unknown_account"
