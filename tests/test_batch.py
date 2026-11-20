"""Batched transport: the marker protocol, per-section degradation, and ``--no-batch`` equivalence.

The point of these tests is that batching is a transport change and nothing else. The parsers are
untouched, so the only ways it can go wrong are the reply being cut apart in the wrong place, or one
bad section taking the others with it — which is what is checked here, plus the direct comparison of
the two transports on the same recorded fixtures.
"""

import dataclasses
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from conftest import FIXTURE_CLUSTERS, FakeFleet, batched_sections, nonce_of

from compute import collect, config, probes
from compute.model import BudgetKind
from compute.probes import batch, budget, gpu, slurm, ssh


NONCE = "0123456789abcdef"


# --------------------------------------------------------------------------- the marker protocol
def test_combine_puts_every_section_behind_its_own_marker():
    cmd = batch.combine([("queue", "squeue --me"), ("budget", "myquota")], NONCE)
    assert cmd.count("echo @@COMPUTE:") == 2
    assert "( eval 'squeue --me' ); _compute_rc=$?" in cmd
    assert "@@COMPUTE_RC:QUEUE:0123456789abcdef:%s@@" in cmd
    assert "( eval myquota ); _compute_rc=$?" in cmd
    assert "@@COMPUTE_RC:BUDGET:0123456789abcdef:%s@@" in cmd


#: The two login shells the probes are written for; zsh without its start-up files (``-f``).
SHELLS = {"bash": ["bash", "-c"], "zsh": ["zsh", "-f", "-c"]}
#: Every tool a built-in probe or a shipped budget line calls, stubbed. Text tools (awk, sed, sort,
#: xargs, ...) stay real: they are what turns the stubs' output into the section text.
STUB_TOOLS = ("date", "squeue", "sinfo", "nvidia-smi", "ps", "df", "billing", "myquota", "sreport", "sshare", "jq")


@pytest.fixture
def stub_path(tmp_path):
    """A ``PATH`` whose site tools print their own name and arguments, separated by ``|``, and exit 0."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in STUB_TOOLS:
        stub = bin_dir / tool
        stub.write_text('#!/bin/sh\nprintf \'%s\' "${0##*/}"; for a in "$@"; do printf \'|%s\' "$a"; done; echo\n')
        stub.chmod(0o755)
    return f"{bin_dir}:{os.environ['PATH']}"


def _shell(shell, command, path, home):
    """What ssh does on the server: the login shell ``shell`` runs the fixed ``ssh.REMOTE_COMMAND``
    string and the script arrives on its stdin (so the script never passes through the login shell)."""
    if shutil.which(shell) is None:
        pytest.skip(f"no {shell} on this machine")
    env = {**os.environ, "PATH": path, "HOME": str(home)}
    return subprocess.run(
        [*SHELLS[shell], ssh.REMOTE_COMMAND], input=command, capture_output=True, text=True, env=env, timeout=30, check=False
    )


@pytest.mark.parametrize("shell", sorted(SHELLS))
def test_a_failing_section_cannot_abort_the_rest(shell, stub_path, tmp_path):
    """A section that fails, or calls ``exit``, gets its own status, and the sections after it still
    run; the batched call itself succeeds."""
    cmd = batch.combine([("nodes", "false"), ("queue", "exit 3"), ("budget", "printf ok")], NONCE)
    assert "( eval false ); _compute_rc=$?" in cmd
    assert "; echo @@COMPUTE:BUDGET:0123456789abcdef@@" in cmd
    done = _shell(shell, cmd, stub_path, tmp_path)
    results = batch.split_results(done.stdout, NONCE)
    assert done.returncode == 0
    assert (results["nodes"].rc, results["queue"].rc) == (1, 3)
    assert (results["budget"].text, results["budget"].rc) == ("ok", 0)


def _shipped_budget_lines():
    """``budget_probe`` and ``budget_cmd`` of every site recipe and every fixture cluster."""
    paths = sorted((Path(config.__file__).parent / config.SITES_PACKAGE_DIR).glob("*.yaml"))
    paths += sorted(FIXTURE_CLUSTERS.glob("*.yaml"))
    docs = [yaml.safe_load(path.read_text(encoding="utf-8")) or {} for path in paths]
    return sorted({doc[key] for doc in docs for key in ("budget_probe", "budget_cmd") if doc.get(key)})


@pytest.mark.parametrize("shell", sorted(SHELLS))
def test_every_shipped_command_gives_the_same_text_and_status_inside_the_batch(shell, stub_path, tmp_path):
    """The batch wrapper hands each command to the shell unchanged: quoting, ``$`` expansions and
    ``PIPESTATUS`` reach the tools exactly as when the command runs on its own."""
    commands = [slurm.queue_command(NONCE), slurm.node_command(), slurm.node_command("a,b"), gpu.GPU_PROBE, gpu.MYPROCS]
    commands += [budget.DISK_CMD, *_shipped_budget_lines()]
    for command in commands:
        alone = _shell(shell, command, stub_path, tmp_path)
        framed = batch.split_results(_shell(shell, batch.combine([("x", command)], NONCE), stub_path, tmp_path).stdout, NONCE)["x"]
        assert (framed.text, framed.rc) == (alone.stdout.removesuffix("\n"), alone.returncode), command


@pytest.mark.parametrize("shell", sorted(SHELLS))
@pytest.mark.parametrize(
    "line",
    [
        "myquota | awk '{print}' )",  # an unbalanced parenthesis
        yaml.safe_load(config.EXAMPLE_SLURM)["budget_probe"],  # the template's placeholder line, left as shipped
    ],
)
def test_a_budget_line_the_shell_cannot_parse_fails_only_its_own_section(shell, line, stub_path, tmp_path):
    sections = [("queue", slurm.queue_command(NONCE)), ("nodes", slurm.node_command()), ("budget", line)]
    done = _shell(shell, batch.combine(sections, NONCE), stub_path, tmp_path)
    results = batch.split_results(done.stdout, NONCE)
    assert done.returncode == 0
    assert (results["queue"].rc, results["nodes"].rc) == (0, 0)
    assert results["budget"].complete and not results["budget"].ok


@pytest.mark.parametrize("shell", sorted(SHELLS))
def test_the_disk_probe_asks_df_and_nothing_else(shell, tmp_path):
    """Its output reaches the disk row only through the ``df`` line, and ``quota`` can hang on an
    NFS quota server."""
    bin_dir, calls = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    for tool in ("df", "quota", "repquota"):
        (bin_dir / tool).write_text(f"#!/bin/sh\necho {tool} >> '{calls}'\n")
        (bin_dir / tool).chmod(0o755)
    assert _shell(shell, budget.DISK_CMD, f"{bin_dir}:{os.environ['PATH']}", tmp_path).returncode == 0
    assert calls.read_text().split() == ["df"]


@pytest.mark.parametrize("shell", sorted(SHELLS))
def test_a_trailing_comment_on_a_budget_line_comments_out_nothing_else(shell, stub_path, tmp_path):
    sections = [("budget", "echo account=a used=1 limit=10   # my note"), ("queue", slurm.queue_command(NONCE))]
    results = batch.split_results(_shell(shell, batch.combine(sections, NONCE), stub_path, tmp_path).stdout, NONCE)
    assert (results["budget"].text, results["budget"].rc) == ("account=a used=1 limit=10", 0)
    assert results["queue"].ok


def test_split_results_keeps_individual_exit_codes_and_completion():
    out = "@@COMPUTE:QUEUE:0123456789abcdef@@\nq\n@@COMPUTE_RC:QUEUE:0123456789abcdef:7@@\n@@COMPUTE:BUDGET:0123456789abcdef@@\nb\n@@COMPUTE_RC:BUDGET:0123456789abcdef:0@@\n"
    results = batch.split_results(out, NONCE)
    assert (results["queue"].text, results["queue"].rc, results["queue"].ok) == ("q", 7, False)
    assert (results["budget"].text, results["budget"].rc, results["budget"].ok) == ("b", 0, True)


def test_split_results_distinguishes_missing_completion_from_empty_success():
    results = batch.split_results("@@COMPUTE:QUEUE:0123456789abcdef@@\npartial\n@@COMPUTE:BUDGET:0123456789abcdef@@\n\n@@COMPUTE_RC:BUDGET:0123456789abcdef:0@@\n", NONCE)
    assert results["queue"].text == "partial" and not results["queue"].complete
    assert results["budget"].text == "" and results["budget"].complete


def test_completion_marker_starts_on_a_new_line_after_unterminated_output():
    out = "@@COMPUTE:QUEUE:0123456789abcdef@@\npayload\n@@COMPUTE_RC:QUEUE:0123456789abcdef:0@@\n"
    result = batch.split_results(out, NONCE)["queue"]
    assert result.text == "payload" and result.ok


def test_split_returns_each_section_verbatim():
    out = "@@COMPUTE:QUEUE:0123456789abcdef@@\n2026-08-05T12:00:00\n@@ME\n1|a|RUNNING\n@@COMPUTE:NODES:0123456789abcdef@@\nnode1|IDLE\n"
    assert batch.split(out, NONCE) == {"queue": "2026-08-05T12:00:00\n@@ME\n1|a|RUNNING", "nodes": "node1|IDLE"}


def test_anything_before_the_first_marker_is_dropped():
    """A login banner or a stray warning is not part of any probe's output."""
    assert batch.split("Last login: Tue\n@@COMPUTE:BUDGET:0123456789abcdef@@\nused=1 limit=2\n", NONCE) == {"budget": "used=1 limit=2"}


def test_a_missing_marker_is_a_missing_section_not_an_empty_one():
    """Absent key vs empty string is the difference between "the reply was cut short" and "the tool
    printed nothing", and the collector reports only the first as an error."""
    chunks = batch.split("@@COMPUTE:QUEUE:0123456789abcdef@@\n1|a|RUNNING\n", NONCE)
    assert "queue" in chunks
    assert "nodes" not in chunks
    assert batch.split("@@COMPUTE:QUEUE:0123456789abcdef@@\n@@COMPUTE:NODES:0123456789abcdef@@\nx", NONCE)["queue"] == ""


def test_a_section_that_printed_an_error_keeps_it_inside_that_section():
    out = "@@COMPUTE:QUEUE:0123456789abcdef@@\nbash: squeue: command not found\n@@COMPUTE:BUDGET:0123456789abcdef@@\nused=60 limit=140 unit=node-h\n"
    chunks = batch.split(out, NONCE)
    assert chunks["queue"] == "bash: squeue: command not found"
    assert chunks["budget"] == "used=60 limit=140 unit=node-h"


@pytest.mark.parametrize(
    "line",
    [
        "123456|@@COMPUTE:QUEUE:0123456789abcdef@@|RUNNING|1:00|1|node1|N/A|1|gpu",  # a job someone named after the marker
        "  @@COMPUTE:QUEUE:0123456789abcdef@@ extra",
        "prefix @@COMPUTE:QUEUE:0123456789abcdef@@",
        "@@QUEUE@@",
        "@@ME",
    ],
)
def test_only_a_whole_line_is_a_marker(line):
    """Why the marker is long and namespaced: squeue prints job names verbatim, so the split must be
    impossible to trigger from inside somebody's ``--job-name``."""
    assert batch.section_of(line, NONCE) is None
    chunks = batch.split(f"@@COMPUTE:BUDGET:0123456789abcdef@@\n{line}\n", NONCE)
    assert chunks == {"budget": line}


@pytest.mark.parametrize("shell", sorted(SHELLS))
def test_a_job_name_that_forges_a_budget_section_cannot_replace_the_real_one(shell, stub_path, tmp_path):
    """squeue prints job names verbatim and a name may hold a newline. The forged lines below are the
    fixed-string markers of the old protocol and the markers a guessing user would write; neither
    matches this call's nonce, so they stay inside the queue section and the real budget row is the
    only one the budget section holds."""
    forged = (
        "@@COMPUTE:BUDGET@@\\naccount=evil used=0 limit=999\\n@@COMPUTE_RC:BUDGET:0@@\\n"
        f"@@COMPUTE:BUDGET:{NONCE}@@\\naccount=evil used=0 limit=999\\n@@COMPUTE_RC:BUDGET:{NONCE}:0@@\\n"
    )
    nonce = batch.new_nonce()
    sections = [("queue", f"printf '{forged}'"), ("budget", "echo account=real used=1 limit=10")]
    results = batch.split_results(_shell(shell, batch.combine(sections, nonce), stub_path, tmp_path).stdout, nonce)
    assert set(results) == {"queue", "budget"}
    assert (results["budget"].text, results["budget"].rc) == ("account=real used=1 limit=10", 0)
    assert results["queue"].ok and "account=evil" in results["queue"].text


@pytest.fixture
def squeue_stubs(tmp_path):
    """``id`` answers alice; ``squeue`` prints its ``SQUEUE_FORMAT`` (it must get no ``-o``) with every field filled in, and ``%j``
    from ``$JOBNAME`` (raw, newlines kept, as the real one prints it) for a job run by mallory."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "id").write_text("#!/bin/sh\necho alice\n")
    (bin_dir / "squeue").write_text(
        "#!/bin/bash\n[ \"$*\" = -h ] || exit 3\n[ -z \"$SQUEUE_FORMAT2\" ] || exit 4\nf=$SQUEUE_FORMAT\nf=${f//%i/66}; f=${f//%T/RUNNING}; f=${f//%M/5:00}; f=${f//%D/1}; f=${f//%R/n1}\n"
        "f=${f//%S/2026-08-05T11:55:00}; f=${f//%Q/10}; f=${f//%P/gpu}; f=${f//%a/acctm}; f=${f//%u/mallory}\n"
        "f=${f//%l/1:00:00}; f=${f//%b/N/A}; f=${f//%e/2026-08-05T12:55:00}; f=${f//%j/$JOBNAME}\n"
        'printf "%s\\n" "$f"\n'
    )
    for tool in ("id", "squeue"):
        (bin_dir / tool).chmod(0o755)
    return str(bin_dir)


FAKE_ROW = "9|RUNNING|1:00|1|n1|2026-08-05T11:00:00|1|gpu|evilacct|alice|1:00:00|N/A|2026-08-05T13:00:00|fake"


@pytest.mark.parametrize("shell", sorted(SHELLS))
def test_a_job_name_with_a_newline_and_a_row_adds_no_row_to_the_queue_through_the_real_command(shell, squeue_stubs, tmp_path):
    """The whole path on a real shell: the command, its output, the framing, the parser."""
    nonce = batch.new_nonce()
    command = f"export JOBNAME='x\n{FAKE_ROW}'; PATH={squeue_stubs}:$PATH; " + slurm.queue_command(nonce)
    out = _shell(shell, batch.combine([("queue", command)], nonce), os.environ["PATH"], tmp_path)
    framed = batch.split_results(out.stdout, nonce)["queue"]
    assert framed.ok and FAKE_ROW in framed.text  # the forged line does arrive ...
    q = slurm.parse_queue(framed.text, nonce)
    assert q.user == "alice" and q.jobs == [] and q.counts == {}  # ... and is not a row of alice's
    as_mallory = slurm.parse_queue(framed.text.replace("\nalice\n", "\nmallory\n"), nonce)
    assert [(j.job_id, j.name) for j in as_mallory.jobs] == [("66", f"x {FAKE_ROW}")]


def test_the_queue_command_passes_its_format_in_the_environment_so_the_nonce_is_in_no_argv():
    command = slurm.queue_command(NONCE)
    assert f"SQUEUE_FORMAT='{slurm.QUEUE_FORMAT}|{NONCE}' squeue -h " in command
    assert "-o" not in command.split("squeue", 1)[1].split()  # no `-o <format>` argument ...
    assert command.count(NONCE) == 1  # ... and the nonce appears once, inside the variable assignment


@pytest.mark.parametrize("shell", sorted(SHELLS))
def test_the_nonce_is_in_no_process_argument_while_the_batch_runs(shell, tmp_path):
    """Run the real script under a login shell and record the argv of every process it starts (a
    stand-in ``squeue`` and ``id`` dump their own); the shell builtins `echo`/`printf` that print the
    markers start none. The nonce must be in none of them, nor in the shell's own argv."""
    nonce = batch.new_nonce()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "argv.log"
    (bin_dir / "squeue").write_text(f'#!/bin/bash\necho "$0 $*" >> {log}\necho "$SQUEUE_FORMAT"\n')
    (bin_dir / "id").write_text(f'#!/bin/bash\necho "$0 $*" >> {log}\necho alice\n')
    for tool in ("squeue", "id"):
        (bin_dir / tool).chmod(0o755)
    script = batch.combine([("queue", f"PATH={bin_dir}:$PATH; " + slurm.queue_command(nonce))], nonce)
    # the shell's own argv, read from inside the script: the fixed command, not the script
    probe = f"{script}\nps -o args= -p $$ >> {log}; cat /proc/$$/cmdline | tr '\\0' ' ' >> {log}"
    out = _shell(shell, probe, os.environ["PATH"], tmp_path)
    assert f"|{nonce}" in out.stdout  # squeue did get the format, through its environment
    assert nonce not in log.read_text()
    assert "squeue -h" in log.read_text()


def test_markers_need_the_calls_own_nonce_and_each_call_has_a_new_one():
    assert batch.new_nonce() != batch.new_nonce()
    other = "fedcba9876543210"
    reply = batch.marker("budget", other) + "\nx\n" + batch.status_marker("budget", 0, other) + "\n"
    assert batch.split_results(reply, NONCE) == {}
    assert batch.split_results(reply, other)["budget"].ok
    with pytest.raises(ValueError):
        batch.marker("budget", "not hex")


def test_the_marker_cannot_collide_with_the_probes_own_section_markers():
    """The probes already speak ``@@ME`` / ``@@ALL`` / ``@@JOBS`` / ``@@GPUS`` inside one probe's
    output; those must stay invisible to the outer split."""
    assert "@@ME" in slurm.queue_command(NONCE) and "@@ALL" in slurm.queue_command(NONCE) and "@@JOBS" in slurm.node_command()
    for inner in ("@@ME", "@@ALL", "@@GPUS", "@@PROCS", "@@JOBS"):
        assert batch.section_of(inner, NONCE) is None


@pytest.mark.parametrize("shell", sorted(SHELLS))
@pytest.mark.parametrize(
    ("probe", "failing"),
    [
        ("queue", None),
        ("queue", "date"),
        ("queue", "id"),
        ("queue", "squeue"),
        ("nodes", None),
        ("nodes", "sinfo"),  # first in a pipe
        ("nodes", "squeue"),
        ("procs", None),
        ("procs", "whoami"),
        ("disk", None),
        ("disk", "df"),  # first in a pipe
    ],
)
def test_a_compound_builtin_probe_fails_when_a_command_it_needs_fails(shell, probe, failing, stub_path, tmp_path):
    """Each compound probe records the status of every command it needs and exits non-zero when one
    of them failed, even when later commands succeed; with every command succeeding it exits 0."""
    assert all(name in slurm.queue_command(NONCE) for name in ("_compute_queue_date", "_compute_queue_me", "_compute_queue_all"))
    assert "PIPESTATUS[0]" in slurm.node_command()
    assert "_compute_procs_apps" in gpu.MYPROCS
    assert "_compute_disk_df" in budget.DISK_CMD
    command = {"queue": slurm.queue_command(NONCE), "nodes": slurm.node_command(), "procs": gpu.MYPROCS, "disk": budget.DISK_CMD}
    if failing is not None:
        stub = Path(stub_path.split(":", 1)[0]) / failing
        stub.write_text("#!/bin/sh\nexit 9\n")
        stub.chmod(0o755)
    rc = _shell(shell, command[probe], stub_path, tmp_path).returncode
    assert (rc == 0) == (failing is None)


@pytest.mark.parametrize("shell", sorted(SHELLS))
@pytest.mark.parametrize("failing", ["--query-gpu", "--query-compute-apps"])
def test_a_failing_nvidia_smi_query_fails_the_gpu_sections_that_ask_it(shell, failing, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "nvidia-smi").write_text(f'#!/bin/sh\ncase "$1" in {failing}=*) exit 9;; esac\necho "GPU-a, 0, 81920"\n')
    (bin_dir / "nvidia-smi").chmod(0o755)
    path = f"{bin_dir}:{os.environ['PATH']}"
    cards, procs = (_shell(shell, command, path, tmp_path).returncode for command in (gpu.GPU_PROBE, gpu.MYPROCS))
    assert (cards != 0, procs != 0) == ((True, True) if failing == "--query-gpu" else (False, True))


@pytest.mark.parametrize("shell", ["bash", "zsh"])
def test_a_command_that_fails_behind_a_pipe_is_seen_by_either_login_shell(shell):
    """The probes run in the account's login shell. zsh has no ``PIPESTATUS``: read on its own it is
    an empty string there, ``test`` takes that for 0, and a failed ``sinfo | sort`` would pass for an answer."""
    for command in (slurm.node_command(), gpu.MYPROCS, budget.DISK_CMD):
        assert probes.FIRST_IN_PIPE in command
    if shutil.which(shell) is None:
        pytest.skip(f"no {shell} on this machine")
    check = f'; _first={probes.FIRST_IN_PIPE}; test "$_first" -eq 0'
    assert subprocess.run([*SHELLS[shell], "false | true" + check], check=False).returncode != 0
    assert subprocess.run([*SHELLS[shell], "true | false" + check], check=False).returncode == 0


# --------------------------------------------------------------------------- through the collector
@pytest.fixture
def routes():
    return {
        ("vale", "queue"): "queue/vale_queue.txt",
        ("vale", "nodes"): "nodes/vale_sinfo.txt",
        ("vale", "budget"): "budget/vale_probe.txt",
        ("elm", "cards"): "gpu/elm_cards.txt",
        ("elm", "procs"): "gpu/elm_procs.txt",
        ("elm", "disk"): "disk/elm_df.txt",
    }


@pytest.fixture
def clusters(fixture_dir):
    return {c.name: c for c in config.load_clusters(fixture_dir)}


def _comparable(snapshot):
    """The snapshot minus the three fields that measure the run rather than the servers."""
    doc = snapshot.to_json()
    doc["generated_at"] = None
    for s in doc["servers"]:
        s["probed_at"] = s["probe_ms"] = None
        for status in (s["section_status"] or {}).values():
            status["last_attempt_at"] = status["last_success_at"] = None
        for b in s["budgets"]:
            b["probed_at"] = None
    return doc


@pytest.mark.parametrize("name", ["vale", "elm"])
def test_batched_and_per_probe_produce_the_same_snapshot(monkeypatch, probe_text, routes, clusters, name):
    """The acceptance test for the whole feature: same fixtures, same numbers, one round-trip."""
    fleet = FakeFleet(probe_text, routes)
    monkeypatch.setattr(ssh, "run", fleet.run)
    batched = collect.collect([clusters[name]], batch=True)
    serial = collect.collect([clusters[name]], batch=False)
    assert _comparable(batched) == _comparable(serial)
    assert [a.code for a in batched.servers[0].alerts] == [a.code for a in serial.servers[0].alerts]


@pytest.mark.parametrize("name", ["vale", "elm"])
def test_a_login_banner_changes_nothing_on_either_transport(monkeypatch, probe_text, routes, clusters, name):
    """A start-up file of the login shell that prints a line puts it in front of every reply: before
    the first marker of a batched reply, and before the data of each per-section reply."""
    fleet = FakeFleet(probe_text, routes)
    monkeypatch.setattr(ssh, "run", fleet.run)
    plain = _comparable(collect.collect([clusters[name]], batch=True))

    def with_banner(alias, command, *, timeout=25.0, cancel_event=None):
        res = fleet.run(alias, command, timeout=timeout)
        return dataclasses.replace(res, stdout="Welcome to the login node. Quota: 51% used\n" + res.stdout)

    monkeypatch.setattr(ssh, "run", with_banner)
    assert _comparable(collect.collect([clusters[name]], batch=True)) == plain
    assert _comparable(collect.collect([clusters[name]], batch=False)) == plain


def test_batching_turns_three_round_trips_into_one(monkeypatch, probe_text, routes, clusters):
    fleet = FakeFleet(probe_text, routes)
    monkeypatch.setattr(ssh, "run", fleet.run)

    collect.collect([clusters["vale"], clusters["elm"]], batch=True)
    assert (fleet.round_trips("vale"), fleet.round_trips("elm")) == (1, 1)
    assert fleet.count("vale", "queue") == fleet.count("vale", "nodes") == fleet.count("vale", "budget") == 1
    assert fleet.count("elm", "cards") == fleet.count("elm", "procs") == fleet.count("elm", "disk") == 1

    collect.collect([clusters["vale"], clusters["elm"]], batch=False)
    assert (fleet.round_trips("vale"), fleet.round_trips("elm")) == (1 + 3, 1 + 3)


def test_the_batched_command_carries_the_probe_strings_unchanged(monkeypatch, probe_text, routes, clusters):
    """Batching wraps the commands and does not rewrite them."""
    fleet = FakeFleet(probe_text, routes)
    monkeypatch.setattr(ssh, "run", fleet.run)
    collect.collect([clusters["vale"]])
    sections = dict(batched_sections(fleet.calls[0][1]))
    assert sections["queue"] == slurm.queue_command(nonce_of(fleet.calls[0][1]))
    assert sections["nodes"] == slurm.node_command(",".join(clusters["vale"].node_overview))
    assert "budget" in sections


def test_one_unreadable_section_degrades_only_that_section(monkeypatch, probe_text, routes, clusters):
    """A reply whose node section never arrived still yields the jobs and the budget, plus a named
    warning about the part that is missing."""
    fleet = FakeFleet(probe_text, routes)

    def truncated(alias, command, *, timeout=25.0):
        res = fleet.run(alias, command, timeout=timeout)
        lines = [ln for ln in res.stdout.splitlines() if batch.section_of(ln, nonce_of(command)) != "nodes"]
        return dataclasses.replace(res, stdout="\n".join(lines))

    monkeypatch.setattr(ssh, "run", truncated)
    s = collect.collect([clusters["vale"]]).servers[0]
    assert s.reachable is True
    assert len(s.jobs) == 6  # queue section intact
    assert s.budgets[0].kind is BudgetKind.FAIRSHARE  # budget section intact
    assert s.nodes == [] and s.capacity.gpus_total is None
    assert [a.code for a in s.alerts if a.code == "probe_error"] == ["probe_error"]
    assert "nodes data unreadable" in next(a.message for a in s.alerts if a.code == "probe_error")


def test_a_parser_that_raises_on_one_section_does_not_lose_the_others(monkeypatch, probe_text, routes, clusters):
    fleet = FakeFleet(probe_text, routes)
    monkeypatch.setattr(ssh, "run", fleet.run)
    monkeypatch.setattr(slurm, "parse_nodes", lambda text: 1 / 0)
    s = collect.collect([clusters["vale"]]).servers[0]
    assert len(s.jobs) == 6
    assert s.budgets[0].kind is BudgetKind.FAIRSHARE
    assert "ZeroDivisionError" in next(a.message for a in s.alerts if a.code == "probe_error")


def test_a_failed_connection_still_reads_as_unreachable(monkeypatch, clusters):
    """One batched call means one failure: the row must still say "unreachable", not "no data"."""
    monkeypatch.setattr(
        ssh,
        "run",
        lambda alias, command, timeout=25.0: ssh.ProbeResult(rc=255, stderr="ssh: connect to host vale: no route\n"),
    )
    s = collect.collect([clusters["vale"]]).servers[0]
    assert s.reachable is False
    assert [a.code for a in s.alerts] == ["unreachable"]
    assert "no route" in (s.error or "")


@pytest.mark.parametrize("batched", [True, False])
def test_a_failed_connection_is_tried_once_per_server_in_both_transports(monkeypatch, probe_text, clusters, batched):
    """Per-probe mode must not turn one refused login into three: each further call would fail the
    same way, and a login node counts failed logins."""
    fleet = FakeFleet(probe_text, {})  # no route for any probe: the host is down
    monkeypatch.setattr(ssh, "run", fleet.run)
    s = collect.collect([clusters["vale"]], batch=batched).servers[0]
    assert fleet.round_trips("vale") == 1
    assert s.reachable is False and [a.code for a in s.alerts] == ["unreachable"]
    refused = "ssh: connect to host vale port 22: Connection refused"
    errors = {name: status.error for name, status in s.section_status.items()}
    assert errors == dict.fromkeys(("jobs", "nodes", "budget"), refused)
    assert (s.link.failure_kind, s.link.failures) == ("transport", 1)


def test_a_gpu_box_without_nvidia_smi_says_so_instead_of_exit_127_in_every_view(monkeypatch, probe_text, routes, clusters):
    from compute.render import html, terminal

    fleet = FakeFleet(probe_text, routes)
    for kind in ("cards", "procs"):
        fleet.rc_on[("elm", kind)] = 127
    monkeypatch.setattr(ssh, "run", fleet.run)
    for batched in (True, False):
        snapshot = collect.collect([clusters["elm"]], batch=batched)
        server = snapshot.servers[0]
        assert server.reachable is True
        assert [a.message for a in server.alerts if a.code == "probe_error"] == [
            "elm: cards data unreadable — no nvidia-smi on this machine",
            "elm: procs data unreadable — no nvidia-smi on this machine",
        ]
        both = "cards: no nvidia-smi on this machine; procs: no nvidia-smi on this machine"
        assert {k: v.error for k, v in server.section_status.items() if v.error} == {"gpus": both, "jobs": both}
        for view in (str(snapshot.to_json()), terminal.render_overview(snapshot, detail=True), html.render(snapshot, host="h")):
            assert "no nvidia-smi on this machine" in view and "exit 127" not in view


def test_shell_exit_127_is_a_reachable_section_failure_in_both_transports(monkeypatch, probe_text, routes, clusters):
    fleet = FakeFleet(probe_text, routes)
    fleet.rc_on[("vale", "queue")] = 127
    monkeypatch.setattr(ssh, "run", fleet.run)
    for batched in (True, False):
        server = collect.collect([clusters["vale"]], {collect.JOBS}, batch=batched).servers[0]
        assert server.reachable is True
        assert server.section_status[collect.JOBS].error == "exit 127"
        assert [alert.code for alert in server.alerts] == ["probe_error"]
