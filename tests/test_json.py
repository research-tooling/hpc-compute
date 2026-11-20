"""``--json`` end to end: a collected snapshot survives the round-trip and carries no formatting.

``test_model.py`` covers the encoder on a hand-built snapshot. This covers the document the tool
actually emits — the one the cache, ``hpc serve`` and any outside consumer will read.
"""

import json

import pytest
from conftest import FakeFleet

from compute import cache, cli, collect, config, refresh
from compute.model import Budget, BudgetKind, FleetSnapshot, SectionStatus, ServerSnapshot
from compute.probes import ssh
from compute.render import jsonout


@pytest.fixture
def snapshot(fixture_dir, probe_text, monkeypatch):
    routes = {
        ("vale", "queue"): "queue/vale_queue.txt",
        ("vale", "nodes"): "nodes/vale_sinfo.txt",
        ("vale", "budget"): "budget/vale_probe.txt",
        ("elm", "cards"): "gpu/elm_cards.txt",
        ("elm", "procs"): "gpu/elm_procs.txt",
        ("elm", "disk"): "disk/elm_df.txt",
    }
    monkeypatch.setattr(ssh, "run", FakeFleet(probe_text, routes).run)
    clusters = {c.name: c for c in config.load_clusters(fixture_dir)}
    return collect.collect([clusters["vale"], clusters["elm"], clusters["deucalion"]])


def test_full_snapshot_round_trips_through_json_text(snapshot):
    restored = FleetSnapshot.from_json(json.loads(jsonout.dumps(snapshot)))
    assert restored == snapshot
    assert restored.to_json() == snapshot.to_json()


def test_the_document_carries_no_formatting_at_all(snapshot):
    """The model invariant, enforced on real output: no ANSI, no bars, no "3.2 GiB" strings."""
    text = jsonout.dumps(snapshot)
    assert "\x1b" not in text
    assert "GiB" not in text and "█" not in text
    doc = json.loads(text)
    used = doc["servers"][1]["gpus"][0]["mem_used_mib"]
    assert isinstance(used, int)
    assert isinstance(doc["servers"][0]["capacity"]["gpus_free"], int)


def test_every_key_is_present_even_for_an_unreachable_server(snapshot):
    doc = json.loads(jsonout.dumps(snapshot))
    assert doc["schema_version"] == 3
    assert [s["name"] for s in doc["servers"]] == ["vale", "elm", "deucalion"]
    down = doc["servers"][2]
    assert down["reachable"] is False
    for key in ("capacity", "budgets", "jobs", "nodes", "gpus", "alerts", "severity", "probe_ms", "error"):
        assert key in down
    assert down["budgets"] and all(b["kind"] is not None for b in down["budgets"])
    assert down["jobs"] == [] and down["nodes"] == []


def test_each_section_carries_its_state_and_threshold_but_no_age(snapshot):
    doc = json.loads(jsonout.dumps(snapshot))
    vale, _, down = doc["servers"]
    assert vale["section_status"]["jobs"]["state"] == "current" and vale["section_status"]["jobs"]["stale_after_s"] == 120
    assert vale["section_status"]["budget"]["stale_after_s"] == 1800
    assert down["section_status"]["jobs"]["state"] == "offline"
    for server in doc["servers"]:
        for entry in server["section_status"].values():
            assert set(entry) == {"last_attempt_at", "last_success_at", "error", "state", "stale_after_s"}
    # The additions belong to the --json view; the stored document does not carry them.
    assert "state" not in snapshot.to_json()["servers"][0]["section_status"]["jobs"]


def test_a_budget_row_says_whether_it_is_the_default_account(snapshot):
    doc = json.loads(jsonout.dumps(snapshot))
    assert [(b["account"], b["current"]) for b in doc["servers"][0]["budgets"]] == [("acct1", True), ("acct2", False)]
    assert [b["current"] for b in doc["servers"][1]["budgets"]] == [False]  # a box has no grant
    # A document written before the field existed still loads, with no account marked.
    for server in doc["servers"]:
        for budget in server["budgets"]:
            del budget["current"]
    assert not any(b.current for s in FleetSnapshot.from_json(doc).servers for b in s.budgets)


def test_severity_is_an_enum_value_everywhere(snapshot):
    doc = json.loads(jsonout.dumps(snapshot))
    allowed = {"ok", "info", "warn", "crit", "unknown"}
    for s in doc["servers"]:
        assert s["severity"] in allowed
        assert all(b["severity"] in allowed for b in s["budgets"])
        assert all(a["severity"] in allowed for a in s["alerts"])
        assert all(j["severity"] in allowed for j in s["jobs"])
        assert all(n["severity"] in allowed for n in s["nodes"])


#: The fields the experiment runner reads from ``hpc info --cached --json`` (its ``rx.py where`` table, which
#: puts budget, grant end, free GPUs and who else is on a machine beside the launch-side facts). Renaming or
#: removing one breaks that table: change the runner's reader and its fixture in the same step.
RUNNER_READS = {
    "document": {"schema_version", "generated_at", "servers"},
    "server": {"name", "kind", "ssh", "reachable", "status", "capacity", "budgets", "jobs", "nodes", "gpus", "alerts"},
    "capacity": {"gpus_free", "gpus_total"},
    "budget": {"account", "grant", "kind", "used", "limit", "unit", "frac", "ends", "resets", "pool", "probed_at"},
    "alert": {"code", "message"},
    "job": {"user", "mine"},  # the queue lists the user's own jobs: their `user` tells "me" from the others on a node
    "node": {"gpu_type", "gpus_total", "gpus_used", "users"},
    "gpu": {"mem_used_mib", "mem_total_mib", "procs"},
    "proc": {"user", "mine"},
}


def test_the_fields_the_experiment_runner_reads_are_all_present(snapshot):
    doc = json.loads(jsonout.dumps(snapshot))
    vale, elm, _ = doc["servers"]
    assert RUNNER_READS["document"] <= set(doc)
    for server in doc["servers"]:
        assert RUNNER_READS["server"] <= set(server)
        assert RUNNER_READS["capacity"] <= set(server["capacity"])
        assert all(RUNNER_READS["budget"] <= set(b) for b in server["budgets"])
        assert all(RUNNER_READS["alert"] <= set(a) for a in server["alerts"])
    # Each list the runner walks is non-empty on some server here, so its item keys are really checked.
    assert vale["nodes"] and all(RUNNER_READS["node"] <= set(n) for n in vale["nodes"])
    assert vale["jobs"] and all(RUNNER_READS["job"] <= set(j) for j in vale["jobs"])
    assert elm["gpus"] and all(RUNNER_READS["gpu"] <= set(g) for g in elm["gpus"])
    procs = [p for g in elm["gpus"] for p in g["procs"]]
    assert procs and all(RUNNER_READS["proc"] <= set(p) for p in procs)
    assert any(s["alerts"] for s in doc["servers"])
    # What the runner relies on beyond the names: the kinds it tells apart and the alias it matches a server by.
    assert (vale["kind"], elm["kind"]) == ("slurm", "box") and vale["ssh"] == "vale"
    assert {b["kind"] for s in doc["servers"] for b in s["budgets"]} <= {
        "quota", "pooled", "fairshare", "disk", "raw", "none", "error"
    }  # fmt: skip


def test_an_alert_about_one_grant_names_it_the_way_the_runner_matches_it():
    """The runner puts an alert on the row of the grant it is about, found by `grant <label>` in the message."""
    cfg = config.parse_cluster({"name": "one", "scheduler": "slurm", "ssh": "one"}, stem="one")
    server = ServerSnapshot(
        "one",
        reachable=True,
        budgets=[
            Budget(kind=BudgetKind.QUOTA, grant="spent", used=95.0, limit=100.0, frac=0.95),
            Budget(kind=BudgetKind.QUOTA, grant="late", used=1.0, limit=100.0, frac=0.01, days_left=9, grant_state="expiring"),
            Budget(kind=BudgetKind.QUOTA, grant="gone", used=1.0, limit=100.0, frac=0.01, grant_state="expired"),
        ],
    )
    collect.derive_alerts(cfg, server)
    named = {(a.code, grant) for a in server.alerts for grant in ("spent", "late", "gone") if f"grant {grant} " in a.message}
    assert named == {("budget_high", "spent"), ("grant_expiring", "late"), ("grant_ended", "gone")}


def test_compact_form_is_a_single_line(snapshot):
    assert "\n" not in jsonout.dumps(snapshot, indent=None)


def test_write_appends_the_newline_a_pipeline_expects(snapshot, capsys):
    jsonout.write(snapshot)
    out = capsys.readouterr().out
    assert out.endswith("\n")
    assert json.loads(out)["schema_version"] == 3


# --------------------------------------------------------------------------- CLI argument shape
def test_a_bare_invocation_means_the_fleet_view():
    assert cli.with_default_command([]) == ["info"]
    assert cli.with_default_command(["vale"]) == ["info", "vale"]
    assert cli.with_default_command(["-d", "--json"]) == ["info", "-d", "--json"]
    assert cli.with_default_command(["--color", "never"]) == ["info", "--color", "never"]


def test_a_real_command_is_left_alone():
    for argv in (["doctor"], ["gpus", "elm"], ["budget", "--json"], ["example", "box"], ["--version"], ["-h"]):
        assert cli.with_default_command(argv) == argv


def test_every_probing_command_accepts_json():
    parser = cli.build_parser()
    for argv in (["info"], ["jobs"], ["nodes"], ["gpus"], ["budget"], ["doctor"]):
        args = parser.parse_args([*argv, "--json"])
        assert args.json is True
    assert parser.parse_args(["budget", "--account", "acct1"]).account == "acct1"
    # Not given -> the flag is absent rather than a stale default from another parser level.
    assert getattr(parser.parse_args(["info"]), "json", False) is False


def test_the_account_flag_is_a_render_time_filter(snapshot):
    """--account narrows the view; the snapshot (and so the cache) keeps every grant."""
    view = cli._filter_account(snapshot, "acct1", {})
    assert [s.name for s in view.servers] == ["vale"]
    assert [b.account for b in view.servers[0].budgets] == ["acct1"]
    assert cli._filter_account(snapshot, "nope", {}).servers == []
    assert len(snapshot.servers[0].budgets) == 2


# --------------------------------------------------------------------------- for scripts: exit codes and errors
@pytest.fixture
def cli_env(snapshot, fixture_dir, tmp_path, monkeypatch):
    """The fixture registry and a scratch cache. ``snapshot`` has armed the fake fleet: vale and elm answer."""
    monkeypatch.setenv(config.CONFIG_ENV, str(fixture_dir))
    monkeypatch.setenv(cache.STATE_ENV, str(tmp_path / "state"))


def test_strict_exits_3_only_when_a_requested_server_did_not_answer(cli_env, capsys):
    assert cli.main(["vale", "--strict", "--color", "never"]) == 0
    assert cli.main(["deucalion", "--color", "never"]) == 0  # without the flag an unreachable server is a row, not an error
    assert cli.main(["deucalion", "--strict", "--color", "never"]) == 3
    capsys.readouterr()
    assert cli.main(["deucalion", "--cached", "--strict", "--json"]) == 3  # the stored attempt is judged the same way
    assert json.loads(capsys.readouterr().out)["servers"][0]["reachable"] is False


def test_strict_judges_the_requested_sections_only():
    failed = {"budget": SectionStatus(error="quota tool timed out"), "jobs": SectionStatus()}
    answering = FleetSnapshot(servers=[ServerSnapshot("a", reachable=True, section_status=failed)])
    assert cli._strict_failed(answering, ("budget",)) is True
    assert cli._strict_failed(answering, ("jobs", "nodes")) is False
    out_of_service = FleetSnapshot(servers=[ServerSnapshot("b", reachable=False, status="access_expired")])
    assert cli._strict_failed(out_of_service, ("jobs",)) is False


def _error(capsys) -> dict:
    out, err = capsys.readouterr()
    assert err == ""  # under --json the error is the document, not prose beside an empty stdout
    doc = json.loads(out)
    assert set(doc) == {"error"} and set(doc["error"]) == {"code", "message"}
    return doc["error"]


def test_under_json_an_error_is_a_document_on_stdout_and_a_nonzero_exit(cli_env, capsys, fixture_dir, tmp_path, monkeypatch):
    assert cli.main(["nope", "--json"]) == 1
    error = _error(capsys)
    assert error["code"] == "unknown_server" and "'nope'" in error["message"]
    assert cli.main(["--cached", "--json"]) == 1
    assert _error(capsys)["code"] == "no_cache"
    assert cli.main(["budget", "--account", "nope", "--json"]) == 1
    assert _error(capsys)["code"] == "unknown_account"

    lone = tmp_path / "clusters"  # a registry whose only cluster has no `node_overview:`
    lone.mkdir()
    (lone / "meluxina.yaml").write_text((fixture_dir / "meluxina.yaml").read_text())
    monkeypatch.setenv(config.CONFIG_ENV, str(lone))
    assert cli.main(["nodes", "--json"]) == 1
    assert _error(capsys)["code"] == "no_node_overview"
    assert cli.main(["nodes"]) == 0  # for a person it stays a remark on stderr
    assert capsys.readouterr().out == ""


def test_the_account_flag_filters_the_json_document(cli_env, capsys):
    assert cli.main(["budget", "--account", "acct1", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert "vale" in [s["name"] for s in doc["servers"]]
    assert {b["account"] for s in doc["servers"] for b in s["budgets"]} == {"acct1"}


def test_an_interrupt_exits_130(cli_env, monkeypatch):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(refresh, "run", interrupted)
    assert cli.main(["--color", "never"]) == 130


def test_the_waiting_line_names_who_has_not_answered_and_erases_itself(capsys):
    waiting = cli._Waiting(True)
    waiting.start(["vega", "meluxina"])
    waiting.done(ServerSnapshot("vega"))
    waiting.done(ServerSnapshot("meluxina"))
    waiting.clear()
    assert capsys.readouterr().err == "waiting: vega, meluxina\r\x1b[Kwaiting: meluxina\r\x1b[K"
    silent = cli._Waiting(False)  # not a terminal, or --json
    silent.start(["vega"])
    silent.clear()
    assert capsys.readouterr().err == ""
