"""The tool's core invariant, enforced mechanically: `hpc` never submits, cancels, requeues or
transports anything, and the only place it talks to another machine is `probes/ssh.py`.

This is what makes the tool safe to run at any moment, including while a sweep is in flight (see the
top of README.md). A source-level grep also catches a code path that is unreachable today: if one of
these tokens or a second `subprocess` import shows up, something can now do the forbidden thing even
if nothing calls it yet.

The invariant is scoped to `src/compute/`, the package that gets installed and run. The repo-root
`install.sh` is outside it: setting up a new machine copies files around, which the CLI must never be
able to do, so it lives in a shell script run by hand that no code path in `hpc` can reach.
"""

import ast
import re
from pathlib import Path

SRC = Path(__file__).parent.parent / "src" / "compute"

#: Forbidden regardless of case or surrounding punctuation, as whole words: `RSYNC -a` and `x.rsync(`
#: match, a longer name such as `rsync_like` does not.
FORBIDDEN = ("sbatch", "scancel", "requeue", "rsync", "sqlite3", "--delete")

#: `#SBATCH ...` is SLURM's own directive-comment syntax (named in docstrings about fs_root and tilde
#: expansion in job scripts this tool never writes), not this tool running the `sbatch` command,
#: which is what the check must catch. Only `sbatch` gets the extra exclusion; every other word is a
#: plain whole-word match.
_EXTRA_EXCLUDE_BEFORE = {"sbatch": "#"}


def _pattern(word: str) -> re.Pattern:
    exclude = "A-Za-z0-9_" + re.escape(_EXTRA_EXCLUDE_BEFORE.get(word, ""))
    return re.compile(rf"(?<![{exclude}]){re.escape(word)}(?![A-Za-z0-9_])", re.IGNORECASE)


_PATTERNS = {word: _pattern(word) for word in FORBIDDEN}

#: The single I/O chokepoint: every remote command runs through `probes.ssh.run`, which is the only
#: function in the package allowed to spawn a subprocess at all.
ALLOWED_SUBPROCESS_MODULE = "probes/ssh.py"


def _source_files() -> list[Path]:
    return sorted(SRC.rglob("*.py"))


def test_no_forbidden_write_or_transport_verbs_anywhere_in_the_source():
    """None of sbatch/scancel/requeue/rsync/sqlite3/--delete appear anywhere under src/compute."""
    hits = []
    for path in _source_files():
        text = path.read_text(encoding="utf-8")
        for word, pattern in _PATTERNS.items():
            if pattern.search(text):
                hits.append(f"{path.relative_to(SRC.parent.parent)}: {word!r}")
    assert not hits, "forbidden token(s) found — this tool must stay read-only:\n" + "\n".join(hits)


def test_subprocess_is_imported_only_by_the_ssh_probe():
    """`subprocess` is how a process reaches outside itself. Confining the import to one file makes
    "does anything else talk to a shell or another machine" a question about one file."""
    offenders = []
    for path in _source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imports_subprocess = any(
            (isinstance(node, ast.Import) and any(alias.name == "subprocess" for alias in node.names))
            or (isinstance(node, ast.ImportFrom) and node.module == "subprocess")
            for node in ast.walk(tree)
        )
        if imports_subprocess and not str(path).endswith(ALLOWED_SUBPROCESS_MODULE):
            offenders.append(str(path.relative_to(SRC.parent.parent)))
    assert offenders == [], f"subprocess imported outside {ALLOWED_SUBPROCESS_MODULE}: {offenders}"
    # The one module that may import it does, so a pass here does not just mean nothing imports it.
    assert (SRC / "probes" / "ssh.py").read_text().count("import subprocess") == 1


#: Words that start a job or escape to a shell. `scontrol` and `sacctmgr` on their own are not listed:
#: `hpc add` runs the read-only `sacctmgr show`.
FORBIDDEN_MORE = ("scontrol update", "srun", "salloc", "os.system", "scp")


def test_no_job_starting_or_shell_escape_words_anywhere_in_the_source():
    hits = []
    for path in _source_files():
        text = path.read_text(encoding="utf-8")
        hits += [f"{path.relative_to(SRC.parent.parent)}: {word!r}" for word in FORBIDDEN_MORE if _pattern(word).search(text)]
    assert not hits, "forbidden token(s) found — this tool must stay read-only:\n" + "\n".join(hits)


# --------------------------------------------------------------------------- the cluster files
#: `budget_probe` and `budget_cmd` are shell text from YAML that runs on a login node as written, so
#: the source scan above says nothing about them. The cluster files this repository ships (the
#: fixtures, and the site recipes under src/compute/sites/) are scanned for the same intent.
FIXTURE_CLUSTERS = Path(__file__).parent / "fixtures" / "clusters"
SITE_RECIPES = SRC / "sites"
COMMAND_KEYS = ("budget_probe", "budget_cmd")

_SLURM_WRITE_VERBS = "update|requeue|requeuehold|hold|uhold|release|suspend|resume|cancel|create|delete|reconfigure|reboot"
_ACCT_WRITE_VERBS = "add|create|modify|delete|remove|update|load|archive|reconfigure"
_STATE_CHANGING = {
    # a command word: not part of a longer word, a path or an option
    "a submitting, cancelling, copying or deleting command": re.compile(
        r"(?<![\w./-])(sbatch|scancel|srun|salloc|rm|mv|cp|tee|scp|rsync)(?![\w-])"
    ),
    "scontrol with a modifying verb": re.compile(rf"\bscontrol\b[^|;&]*?\b({_SLURM_WRITE_VERBS})\b"),
    "sacctmgr with a modifying verb": re.compile(rf"\bsacctmgr\b[^|;&]*?\b({_ACCT_WRITE_VERBS})\b"),
    # `>` or `>>` to anything but /dev/null or another descriptor (`2>&1`). `>=` is awk's comparison;
    # a bare `>` inside an awk program is flagged on purpose, because there it writes a file.
    "output redirected to a file": re.compile(r"(?<!>)>>?(?![>=])(?!\s*(?:/dev/null(?![\w./-])|&[0-9-]))"),
}


def _state_changing(command: str) -> list[str]:
    return [what for what, pattern in _STATE_CHANGING.items() if pattern.search(command)]


def test_the_command_scan_tells_read_only_uses_from_state_changing_ones():
    read_only = [
        "scontrol show node n1 2>/dev/null",
        "sacctmgr -nP show assoc user=$USER format=account 2>/dev/null | sort -u",
        "COLUMNS=200 myquota 2>&1 | awk -F'|' 'NF>=5 && $3 >= 0 {print $1}' >/dev/null",
        "bash -lc 'module load accountcheck >/dev/null 2>&1 && accountcheck --json' >> /dev/null",
        "/opt/site/bin/rm-report.sh --format=cp437; echo warm; sshare -U",
    ]
    assert [(c, _state_changing(c)) for c in read_only if _state_changing(c)] == []
    state_changing = [
        "sbatch job.sh", "scancel 1", "srun hostname", "salloc -N1", "x; rm -rf ~", "mv a b", "scp a h:", "rsync a b",
        "scontrol update JobId=1 TimeLimit=1", "scontrol -o requeue 1", "sacctmgr -i modify user x set fairshare=1",
        "myquota > out.txt", "myquota >> ~/log", "myquota 2>err", "myquota >/dev/nullx", "awk '{print > \"f\"}'",
        "myquota | tee q.txt", "cp a b",
    ]  # fmt: skip
    assert [c for c in state_changing if not _state_changing(c)] == []


def test_no_command_in_the_shipped_cluster_files_changes_state():
    import yaml

    scanned, hits = 0, []
    fixtures = sorted(FIXTURE_CLUSTERS.glob("*.yaml"))
    assert fixtures, f"no cluster files under {FIXTURE_CLUSTERS}"
    recipes = sorted(SITE_RECIPES.glob("*.yaml"))
    assert SITE_RECIPES.is_dir() and recipes, f"no site recipes under {SITE_RECIPES}"
    for path in fixtures + recipes:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for key in COMMAND_KEYS:
            if data.get(key) is not None:
                scanned += 1
                hits += [f"{path.name}: {key}: {what}" for what in _state_changing(str(data[key]))]
    assert scanned > 0, "no budget_probe or budget_cmd found — the scan would pass on nothing"
    assert not hits, "a cluster file's command is not read-only:\n" + "\n".join(hits)
