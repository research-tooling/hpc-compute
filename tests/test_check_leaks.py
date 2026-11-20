"""``scripts/check_leaks.py``: finds listed strings in tracked files, file names and history, and never
prints what it found."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_leaks.py"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A git repository with two commits: the first adds a file naming ``quartzhost``, the second
    removes that name again and adds a file named after ``mapleridge``, which it also names after
    an ANSI escape."""
    monkeypatch.setenv("HOME", str(tmp_path))  # no ~/.gitconfig (signing, hooks) from the machine
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    root = tmp_path / "repo"
    root.mkdir()

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args], cwd=root, check=True, capture_output=True
        )

    git("init", "-q")
    (root / "a.txt").write_text("first\nrun on quartzhost\n")
    git("add", ".")
    git("commit", "-q", "-m", "first")
    (root / "a.txt").write_text("first\nrun on a server\n")
    (root / "notes").mkdir()
    (root / "notes" / "mapleridge_log.txt").write_text("nothing\nseen on \x1b[1mmapleridge\x1b[0m today\n")
    git("add", ".")
    git("commit", "-q", "-m", "second")
    return root


def _run(root, *args):
    done = subprocess.run([sys.executable, str(SCRIPT), *args], cwd=root, capture_output=True, text=True, env=os.environ)
    return done.returncode, done.stdout + done.stderr


def test_hits_are_reported_by_place_and_pattern_number_only(repo, tmp_path):
    listing = tmp_path / "private.txt"
    listing.write_text("# invented names\n(?<![a-z0-9])mapleridge(?![a-z0-9])\n\nquartzhost  \n")
    rc, out = _run(repo, "--list", str(listing))
    assert rc == 1
    assert "notes/***_log.txt:0: pattern 2 (file name)" in out
    assert "notes/***_log.txt:2: pattern 2" in out  # after an ANSI escape, which counts as a separator
    assert "pattern 4" not in out  # the name is gone from the tree, though not from the history
    assert "mapleridge" not in out.lower() and "quartzhost" not in out.lower()

    rc, out = _run(repo, "--list", str(listing), "--history")
    assert rc == 1 and ":a.txt:" in out and "pattern 4" in out
    assert "mapleridge" not in out.lower() and "quartzhost" not in out.lower()

    listing.write_text("(?<![a-z0-9])birchwood(?![a-z0-9])\n")
    assert _run(repo, "--list", str(listing), "--history")[0] == 0


def test_a_missing_empty_or_broken_list_is_exit_2(repo, tmp_path):
    assert _run(repo, "--list", str(tmp_path / "absent.txt"))[0] == 2
    empty = tmp_path / "empty.txt"
    empty.write_text("# only a comment\n\n")
    assert _run(repo, "--list", str(empty))[0] == 2
    broken = tmp_path / "broken.txt"
    broken.write_text("quartz(host\n")
    rc, out = _run(repo, "--list", str(broken))
    assert rc == 2 and "line 1" in out and "quartz" not in out
