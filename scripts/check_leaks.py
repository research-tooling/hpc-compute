#!/usr/bin/env python3
"""Search the repository for strings that must not be published, listed in a private file.

    python scripts/check_leaks.py --list PATH [--history]

PATH holds one regular expression per line; blank lines and lines starting with ``#`` are skipped.
Every pattern is matched case-insensitively against the content and the path of every tracked file
(``git ls-files``), and with ``--history`` also against the message and the patch of every commit
reachable from HEAD. An ANSI color escape counts as a separator: a line is also searched with its
escapes removed, so a pattern anchored on "no letter before the name" still finds a name that
follows ``ESC[1m``.

A hit is printed as ``file:line: pattern N``, where N is the line of PATH that holds the pattern.
Neither the matched text nor the pattern is printed, and the part of a path that matches a pattern
is shown as ``***``, so the output can be shared. Keep PATH outside the repository: it is the list
of what must stay private.

Exit status: 0 no hit, 1 at least one hit, 2 the list is missing, unreadable, empty or holds an
invalid pattern, or the working directory is not in a git repository.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

#: An ANSI SGR escape, as a byte (ESC) or as it is spelled in source code (\033, \x1b, \e, \u001b).
_ANSI = re.compile(r"(?:\x1b|\\033|\\x1b|\\e|\\u001b)\[[0-9;]*m")


def load_patterns(path: Path) -> list[tuple[int, re.Pattern[str]]]:
    """``(line number, compiled pattern)`` for every pattern line of ``path``. Raises ``ValueError``
    naming the line number (never its content) for a pattern that does not compile."""
    patterns = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            patterns.append((number, re.compile(line.strip(), re.IGNORECASE)))
        except re.error:
            raise ValueError(f"line {number} of the list is not a valid regular expression") from None
    return patterns


def matching(text: str, patterns: list[tuple[int, re.Pattern[str]]]) -> list[int]:
    """The numbers of the patterns that match ``text`` or ``text`` with its ANSI escapes removed."""
    plain = _ANSI.sub("", text)
    return [number for number, pattern in patterns if pattern.search(text) or pattern.search(plain)]


def mask(path: str, patterns: list[tuple[int, re.Pattern[str]]]) -> str:
    for _number, pattern in patterns:
        path = pattern.sub("***", path)
    return path


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout.decode("utf-8", errors="replace")


def scan_tree(patterns: list[tuple[int, re.Pattern[str]]]) -> list[str]:
    hits = []
    for name in _git("ls-files", "-z").split("\0"):
        if not name:
            continue
        shown = mask(name, patterns)
        hits += [f"{shown}:0: pattern {number} (file name)" for number in matching(name, patterns)]
        try:
            text = Path(name).read_bytes().decode("utf-8", errors="replace")
        except OSError:
            continue  # listed but deleted in the working tree
        for line_number, line in enumerate(text.splitlines(), start=1):
            hits += [f"{shown}:{line_number}: pattern {number}" for number in matching(line, patterns)]
    return hits


def scan_history(patterns: list[tuple[int, re.Pattern[str]]]) -> list[str]:
    """One hit per commit, file (or message) and pattern, with the line of the commit's patch."""
    hits: list[str] = []
    seen: set[tuple[str, str, int]] = set()
    commit, where, offset = "", "(message)", 0
    log = _git("log", "HEAD", "-p", "--no-color", "--no-ext-diff", "--format=@@COMMIT %h%n%B")
    for line in log.splitlines():
        if line.startswith("@@COMMIT "):
            commit, where, offset = line.split(" ", 1)[1], "(message)", 0
            continue
        offset += 1
        if line.startswith("diff --git "):
            # `diff --git a/<old> b/<new>`: the file the following lines belong to, masked like any path.
            where = mask(line.split(" b/", 1)[-1], patterns)
            offset = 0
        for number in matching(line, patterns):
            if (commit, where, number) not in seen:
                seen.add((commit, where, number))
                hits.append(f"{commit}:{where}:{offset}: pattern {number}")
    return hits


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", type=Path, required=True, metavar="PATH", help="one regular expression per line")
    ap.add_argument("--history", action="store_true", help="also search every commit reachable from HEAD")
    args = ap.parse_args(argv)
    try:
        patterns = load_patterns(args.list)
    except (OSError, UnicodeDecodeError) as exc:
        print(f"check_leaks: cannot read the list: {exc.__class__.__name__}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"check_leaks: {exc}", file=sys.stderr)
        return 2
    if not patterns:
        print("check_leaks: the list holds no pattern", file=sys.stderr)
        return 2
    try:
        root = _git("rev-parse", "--show-toplevel").strip()
    except (OSError, subprocess.CalledProcessError):
        print("check_leaks: not inside a git repository", file=sys.stderr)
        return 2
    os.chdir(root)
    hits = scan_tree(patterns)
    if args.history:
        hits += scan_history(patterns)
    for hit in hits:
        print(hit)
    scope = "tracked files and history" if args.history else "tracked files"
    print(f"check_leaks: {len(hits)} hit(s) for {len(patterns)} pattern(s) in the {scope}", file=sys.stderr)
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
