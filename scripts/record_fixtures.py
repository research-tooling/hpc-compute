#!/usr/bin/env python3
"""Record live probe output as test fixtures; for development only, not shipped in the wheel.

The parsers in ``compute.probes`` are tested against text real sites printed, because the cases
that matter are the ones nobody would invent: ``StartTime=Unknown`` on a healthy queue, a site that
gives every pending job priority 1, ANSI escapes surviving a non-tty ssh, a box-drawing billing
table. Hand-written fixtures encode what their author expects a site to print.

    uv run python scripts/record_fixtures.py --list
    uv run python scripts/record_fixtures.py --redact                   # every server in the registry
    uv run python scripts/record_fixtures.py --redact meluxina vega     # named servers
    uv run python scripts/record_fixtures.py --redact --rename PRIVATE.tsv

Anything committed must be redacted. ``--redact`` rewrites usernames to ``userN``, account IDs to
``acctN``/``pN``/``projN`` and job names to ``jobN``, and prints the mapping to stderr only: the
mapping is what would de-anonymize the fixtures, so it is never written into the repository. The
files are written once, after the last server answered and after redaction. Without ``--redact``
the script writes only to an ``--out`` directory outside the repository. The queue reply lists
every user's jobs, so its user and job-name columns are rewritten by position (``redact_queue``),
not by searching for known tokens. Accounts are replaced in every recorded file: those of the
cluster files, of the queue's account column, of ``account=`` lines and of the first column of a
budget tool's table (``harvest``). ``--raw-dir`` keeps the unredacted replies in
a directory outside the repository, so a redaction that missed something can be redone locally
without probing the site again. The structure is otherwise kept byte for byte (same columns, same
ANSI escapes, same box-drawing characters), because that structure is what the parsers parse.

``--rename FILE`` replaces the names of machines that are not public (a cluster, a workstation, a
node) with invented ones, in the recorded text and in the output file names, after ``--redact``.
FILE holds one ``old<TAB>new`` pair per line (blank lines and ``#`` comments skipped) and stays
outside the repository: it is the key to the invented names. A name matches only where no letter
or digit is next to it (``vale`` in ``vale_queue`` and ``p_vale``, not in ``valerie``; an ANSI escape
right before a name counts as a separator), ignoring case and keeping the case it found (``VALE``
becomes the new name in upper case); the longest name goes first.

``--redact`` also anonymizes what the names above leave: the numbers a site prints that tie a
recording to a moment or a machine. Every job ID is replaced by a random one with the same number of
digits, in the same order (``renumber_jobs``); every absolute date and time of one server's
recording moves by one random offset of 20 to 200 days, in either direction, so durations and times
relative to the recorded clock stay what they were (``shift_times``); the number of each node name
moves by one random offset per name prefix, with the width and zero padding kept, in node lists, in
ranges such as ``gnx[301-304,310]`` and in reasons (``shift_nodes``); every process ID is replaced
by a random one, the same one wherever it appears in the file (``renumber_pids``). The offsets and
mappings come from the system's random source and are not printed or stored.

Review the diff before committing. A recording is raw site output; it can contain a node name, a
path or another user's login that the automatic mapping did not know about.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
import time
from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from compute import config
from compute.probes import batch
from compute.probes import budget as budget_probe
from compute.probes import gpu, slurm, ssh

#: The terminator the recorded queue command ends its rows with. The recorded files keep the rows
#: WITHOUT it (the tests add the terminator of their own call), so it is cut off again below.
RECORD_NONCE = batch.new_nonce()
FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def probes_for(cfg: config.ClusterConfig) -> list[tuple[str, str, str]]:
    """``(category, filename-stem, command)`` for one server."""
    out: list[tuple[str, str, str]] = []
    if cfg.kind is config.Kind.BOX:
        out.append(("gpu", f"{cfg.name}_cards", gpu.GPU_PROBE))
        out.append(("gpu", f"{cfg.name}_procs", gpu.MYPROCS))
        out.append(("disk", f"{cfg.name}_df", budget_probe.DISK_CMD))
        return out
    out.append(("queue", f"{cfg.name}_queue", slurm.queue_command(RECORD_NONCE)))
    if cfg.node_overview is not None:
        out.append(("nodes", f"{cfg.name}_sinfo", slurm.node_command(",".join(cfg.node_overview))))
    if cfg.budget_probe:
        # The probe runs verbatim — no substitution; it prints one account= line per account.
        out.append(("budget", f"{cfg.name}_probe", cfg.budget_probe))
    if cfg.budget_cmd:
        out.append(("budget", f"{cfg.name}_cmd", cfg.budget_cmd))
    return out


# --------------------------------------------------------------------------- redaction
class Redactor:
    """Deterministic token -> placeholder mapping, longest token first so no substring leaks."""

    def __init__(self) -> None:
        self.mapping: dict[str, str] = {}
        self._counters: dict[str, int] = {}
        #: tokens replaced only in the column they were read from, never searched for elsewhere: a
        #: stranger's job called ``gpu`` must not rewrite a partition.
        self._column_only: set[str] = set()

    def add(self, token: str, prefix: str, *, everywhere: bool = True) -> str:
        token = (token or "").strip()
        if everywhere:
            self._column_only.discard(token)
        if not token or token in self.mapping:
            return self.mapping.get(token, "")
        self._counters[prefix] = self._counters.get(prefix, 0) + 1
        self.mapping[token] = f"{prefix}{self._counters[prefix]}"
        if not everywhere:
            self._column_only.add(token)
            return self.mapping[token]
        # Sites print the same identifier in both cases (a lowercase SLURM account, an uppercase
        # project directory). Map the variant to the matching variant of the same placeholder so the
        # fixture stays internally consistent.
        for variant, replacement in ((token.upper(), self.mapping[token].upper()), (token.lower(), self.mapping[token])):
            if variant != token and variant not in self.mapping:
                self.mapping[variant] = replacement
        return self.mapping[token]

    def apply(self, text: str) -> str:
        for token in sorted(self.mapping.keys() - self._column_only, key=len, reverse=True):
            text = re.sub(rf"\b{re.escape(token)}\b", self.mapping[token], text)
        return text

    def report(self) -> str:
        return "\n".join(f"  {k} -> {v}" for k, v in sorted(self.mapping.items(), key=lambda kv: kv[1]))


def _account_prefix(account: str) -> str:
    return "p" if re.fullmatch(r"p\d+", account) else "acct"


def seed_from_configs(red: Redactor, clusters: list[config.ClusterConfig]) -> None:
    """Accounts and $HOME-derived usernames are knowable up front; job names are not."""
    for cfg in clusters:
        for alloc in cfg.allocations.values():
            if not alloc.account:
                continue
            red.add(alloc.account, _account_prefix(alloc.account))
        for root in [cfg.fs_root, *(a.fs_root for a in cfg.allocations.values())]:
            if root and "/" in str(root):
                tail = str(root).rstrip("/").rsplit("/", 1)[-1]
                # A path ending in a token with a digit in it is a home named after the user or a
                # project dir named after the grant — both identify a person or an award.
                if tail not in red.mapping and any(ch.isdigit() for ch in tail):
                    red.add(tail, "proj" if tail.upper() == tail else "user")


def redact_queue(red: Redactor, text: str) -> str:
    """Rewrite the identifying columns of a ``slurm.queue_command`` reply in place: the ``@@ME`` user
    line, and in every job row the account (``%a``), the user (``%u``) and the job name (``%j``).

    By position, because the reply carries every job on the cluster: thousands of other users' job
    names, any of which may equal a partition or state name. The recording user's own login
    (``@@ME``) and every account are also replaced wherever they appear, in this and every other
    recorded file.
    """
    n = len(slurm._QUEUE_FIELDS)
    account, user, name = (slurm._QUEUE_FIELDS.index(f) for f in ("account", "user", "name"))
    out: list[str] = []
    section = ""
    for line in text.splitlines():
        if line.strip() in ("@@ME", "@@ALL"):
            section = line.strip()
        elif section == "@@ME" and line.strip():
            line = red.add(line, "user")
        elif section == "@@ALL":
            p = line.split("|", n - 1)
            if len(p) == n:
                # An account is replaced in every recorded file: the budget output names the same accounts.
                p[account] = red.add(p[account], _account_prefix(p[account].strip())) or p[account]
                p[user] = red.add(p[user], "user", everywhere=False) or p[user]
                p[name] = red.add(p[name], "job", everywhere=False) or p[name]
                line = "|".join(p)
        out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


#: What separates the columns of a site tool's table: blanks, ASCII bars and box-drawing bars.
_COLUMNS = re.compile(r"[\s|│┃]+")


def _account_cell(token: str) -> bool:
    """Whether the first cell of a budget table row can be an account: a name SLURM accepts, with a
    letter in it (not a date or a number), and not a summary row such as ``total``."""
    return (
        config.valid_account(token) and any(ch.isalpha() for ch in token) and token.lower() not in budget_probe._NOT_AN_ACCOUNT
    )


def harvest(red: Redactor, category: str, text: str) -> None:
    """Learn the tokens only the output itself reveals: the recording user's login, other users, and
    the accounts a budget tool prints that the registry does not list."""
    if category == "budget":
        rows, _star = budget_probe.parse_account_lines(text)
        for row in rows:
            red.add(row["account"], _account_prefix(row["account"]))
        for line in text.splitlines():
            cells = [cell for cell in _COLUMNS.split(line) if cell]
            # A row of a site tool's own table: the account first, its numbers after it.
            if "account=" not in line and cells and _account_cell(cells[0]) and any(ch.isdigit() for ch in "".join(cells[1:])):
                red.add(cells[0], _account_prefix(cells[0]))
    elif category == "nodes":
        seen_jobs = False
        for line in text.splitlines():
            if line.strip() == "@@JOBS":
                seen_jobs = True
                continue
            if seen_jobs and "|" in line:
                red.add(line.split("|")[1].strip(), "user")
    elif category == "gpu":
        section = ""
        for line in text.splitlines():
            if line.strip().startswith("@@"):
                section = line.strip()
                continue
            if section == "@@ME":
                red.add(line.strip(), "user")
            elif section == "@@PROCS" and "|" in line:
                red.add(line.split("|")[0].strip(), "user")


#: An ANSI SGR escape: the text right after one starts a new word, although the escape ends in a letter.
_ANSI = re.compile(r"(\x1b\[[0-9;]*m)")


def load_renames(path: Path) -> list[tuple[str, str]]:
    """The ``old<TAB>new`` pairs of a rename file, longest old name first. Raises ``ValueError``
    naming the line number (never its content) for a line that is not one such pair."""
    pairs: list[tuple[str, str]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 2 or not fields[0].strip() or not fields[1].strip():
            raise ValueError(f"{path}:{number}: expected old<TAB>new")
        pairs.append((fields[0].strip(), fields[1].strip()))
    if not pairs:
        raise ValueError(f"{path}: no old<TAB>new pair")
    return sorted(pairs, key=lambda pair: len(pair[0]), reverse=True)


def _with_case(found: str, new: str) -> str:
    if found.isupper():
        return new.upper()
    if found[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


def rename(text: str, pairs: list[tuple[str, str]]) -> str:
    """``text`` with every old name of ``pairs`` replaced by its new one (see the module docstring)."""
    chunks = _ANSI.split(text)
    for old, new in pairs:
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(old)}(?![A-Za-z0-9])", re.IGNORECASE)
        # Odd chunks are the escapes themselves; each even chunk is searched on its own.
        chunks = [
            chunk if i % 2 else pattern.sub(lambda m: _with_case(m.group(0), new), chunk) for i, chunk in enumerate(chunks)
        ]
    return "".join(chunks)


# --------------------------------------------------------------------------- anonymization
# What redaction leaves after the names: job IDs, node numbers, absolute times and process IDs. Each
# transform is a function of the text and a ``random.Random``, so a test can seed it; the recorder
# itself uses the system's random source and keeps nothing.

#: A job ID at the start of a queue row, before any array suffix (``_7``, ``_[1-10%5]``) or ``+N``.
_JOB_ID = re.compile(r"\d+")


def queue_job_ids(text: str) -> list[str]:
    """The distinct base job IDs of a queue reply's ``@@ALL`` section, in order of appearance."""
    found: dict[str, None] = {}
    section = ""
    for line in text.splitlines():
        if line.strip() in ("@@ME", "@@ALL"):
            section = line.strip()
        elif section == "@@ALL" and (m := _JOB_ID.match(line)):
            found[m.group(0)] = None
    return list(found)


def job_id_mapping(
    ids: Iterable[str], rng: random.Random, *, keep: Iterable[str] = (), known: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Old job ID -> new one: random, with as many digits as the old one, and in the same order.

    Per digit count, the old IDs are sorted and given the same number of sorted random draws, so a
    newer job stays the higher number. IDs in ``keep`` (placeholders) map to themselves and are
    never drawn; IDs in ``known`` (already mapped for another file) keep the new ID they got there,
    so a job has one ID in every file. A new ID never equals an old one of this file.
    """
    keep = set(keep)
    known = dict(known or {})
    old = set(ids)
    forbidden = old | keep | set(known.values())
    mapping = {i: i for i in old & keep} | {i: known[i] for i in old & known.keys() - keep}
    fresh = sorted(old - keep - known.keys(), key=int)
    for digits in sorted({len(i) for i in fresh}):
        group = [i for i in fresh if len(i) == digits]
        low, high = 10 ** (digits - 1) if digits > 1 else 0, 10**digits - 1
        if high - low + 1 < 4 * len(group) + len(forbidden):
            raise ValueError(f"not enough {digits}-digit job IDs to renumber {len(group)} jobs")
        drawn: set[int] = set()
        while len(drawn) < len(group):
            n = rng.randint(low, high)
            if str(n) not in forbidden:
                drawn.add(n)
        mapping.update(zip(group, (str(n) for n in sorted(drawn)), strict=True))
    return mapping


def renumber_jobs(text: str, mapping: Mapping[str, str]) -> str:
    """``text`` with the base job ID of every ``@@ALL`` row replaced; the array suffix stays."""
    out: list[str] = []
    section = ""
    for line in text.splitlines():
        if line.strip() in ("@@ME", "@@ALL"):
            section = line.strip()
        elif section == "@@ALL" and (m := _JOB_ID.match(line)) and m.group(0) in mapping:
            line = mapping[m.group(0)] + line[m.end() :]
        out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


#: A date (``2027-03-04``) or a date and time (``2027-03-04T10:59:37``), as ``date`` and ``squeue`` print them.
_TIMESTAMP = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?:T(\d{2}:\d{2}:\d{2}))?(?!\d)")


def random_time_offset(rng: random.Random) -> timedelta:
    """A whole number of minutes between 20 and 200 days, forward or backward."""
    minutes = rng.randint(20 * 24 * 60, 200 * 24 * 60)
    return timedelta(minutes=minutes * rng.choice((-1, 1)))


def shift_times(text: str, offset: timedelta) -> str:
    """``text`` with every date and date-time moved by ``offset``, in the format it had. A date
    without a time moves by the days the offset reaches from midnight. Durations (``3:02:04``,
    ``8-08:00:00``) and ``N/A`` are not dates and stay."""

    def move(m: re.Match[str]) -> str:
        try:
            when = datetime.fromisoformat(f"{m.group(1)}T{m.group(2) or '00:00:00'}")
        except ValueError:
            return m.group(0)
        when += offset
        return when.strftime("%Y-%m-%dT%H:%M:%S") if m.group(2) else when.strftime("%Y-%m-%d")

    return _TIMESTAMP.sub(move, text)


#: A node name or a hostlist of one prefix: ``gnx123``, ``cnx[0701-0716,0720]``.
_NODE_LIST = re.compile(r"(?<![A-Za-z0-9])([A-Za-z][A-Za-z-]*?)(\[[0-9,-]+\]|\d+)(?![A-Za-z0-9\[])")


def queue_node_prefixes(text: str) -> set[str]:
    """The node-name prefixes in the node-list column of a queue reply (not a pending job's reason,
    which is wrapped in parentheses; not the placeholder ``node``, which has no number)."""
    prefixes: set[str] = set()
    section = ""
    for line in text.splitlines():
        if line.strip() in ("@@ME", "@@ALL"):
            section = line.strip()
        elif section == "@@ALL" and line.count("|") >= len(slurm._QUEUE_FIELDS) - 1:
            # ``%R``: the node list of a running job, the reason (in parentheses) of a pending one.
            nodes = line.split("|")[slurm._QUEUE_FIELDS.index("reason")]
            if not nodes.startswith("("):
                prefixes.update(m.group(1) for m in _NODE_LIST.finditer(nodes))
    return prefixes


def _numbers(spec: str) -> list[str]:
    """The numbers of ``[0021-0056,0061]`` or of a bare ``526``, as written."""
    return [n for part in spec.strip("[]").split(",") for n in part.split("-") if n]


def node_numbers(text: str, prefixes: Iterable[str]) -> dict[str, list[str]]:
    """Every number written after each of ``prefixes`` in ``text``, as written (zero padding kept)."""
    found: dict[str, list[str]] = {p: [] for p in prefixes}
    for m in _node_pattern(found).finditer(text):
        found[m.group(1)].extend(_numbers(m.group(2)))
    return found


def _node_pattern(prefixes: Iterable[str]) -> re.Pattern[str]:
    alternatives = "|".join(re.escape(p) for p in sorted(prefixes, key=len, reverse=True)) or "(?!)"
    return re.compile(rf"(?<![A-Za-z0-9])({alternatives})(\[[0-9,-]+\]|\d+)(?![A-Za-z0-9\[])")


def node_offsets(numbers: Mapping[str, list[str]], rng: random.Random) -> dict[str, int]:
    """One offset per prefix, never 0, such that every number keeps its written width (no sign, no
    new digit; a zero-padded number may fall to 0, an unpadded one keeps its leading digit) and, where
    the room allows, no shifted number equals an original one."""
    offsets: dict[str, int] = {}
    for prefix, written in numbers.items():
        if not written:
            continue
        low = max((0 if n.startswith("0") or len(n) == 1 else 10 ** (len(n) - 1)) - int(n) for n in written)
        high = min(10 ** len(n) - 1 - int(n) for n in written)
        if low > high:  # numbers of mixed widths: only a number that stays non-negative is required
            low, high = max(-int(n) for n in written), max(len(written), 50)
        originals = {int(n) for n in written}
        choices = [o for o in range(low, high + 1) if o]
        if not choices:
            raise ValueError(f"no usable offset for node prefix {prefix!r}")
        for _ in range(200):
            offset = rng.choice(choices)
            if not originals & {int(n) + offset for n in written}:
                break
        offsets[prefix] = offset
    return offsets


def shift_nodes(text: str, offsets: Mapping[str, int]) -> str:
    """``text`` with the number of every node name of the prefixes in ``offsets`` moved by that
    prefix's offset: plain names, both ends of every range and list entry, and names inside reasons."""

    def move(number: str, prefix: str) -> str:
        return str(int(number) + offsets[prefix]).zfill(len(number))

    def sub(m: re.Match[str]) -> str:
        prefix, spec = m.group(1), m.group(2)
        if not spec.startswith("["):
            return prefix + move(spec, prefix)
        return prefix + "[" + re.sub(r"\d+", lambda n: move(n.group(0), prefix), spec[1:-1]) + "]"

    return _node_pattern(offsets).sub(sub, text)


def renumber_pids(text: str, rng: random.Random) -> str:
    """``text`` with every process ID of the ``@@PROCS`` rows of a GPU process listing (the second
    ``|`` column) replaced by a random one of the same length; one ID is one new ID everywhere in the
    file, so a process holding memory on two cards stays one process."""
    rows: list[tuple[str, list[str]]] = []
    section = ""
    for line in text.splitlines():
        if line.strip().startswith("@@"):
            section = line.strip()
        rows.append((section, line.split("|")))
    old = {f[1] for sec, f in rows if sec == "@@PROCS" and len(f) > 1 and f[1].isdigit()}
    mapping: dict[str, str] = {}
    taken = set(old)
    for pid in sorted(old):
        while True:
            new = str(rng.randint(10 ** (len(pid) - 1) if len(pid) > 1 else 0, 10 ** len(pid) - 1))
            if new not in taken:
                break
        taken.add(new)
        mapping[pid] = new
    out = []
    for sec, fields in rows:
        if sec == "@@PROCS" and len(fields) > 1 and fields[1] in mapping:
            fields[1] = mapping[fields[1]]
        out.append("|".join(fields))
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def anonymize_recording(
    files: Mapping[str, str],
    rng: random.Random,
    *,
    known_jobs: dict[str, str] | None = None,
    keep_jobs: Iterable[str] = (),
    shift_node_prefixes: Iterable[str] | None = None,
) -> dict[str, str]:
    """The texts of one server's recording (``{"queue/x_queue": text, ...}``, keyed by category and
    stem) with job IDs, times, node numbers and process IDs anonymized: one time offset and one node
    offset per prefix for the whole recording, one job ID mapping per file (shared through
    ``known_jobs``, which this call extends, so a job keeps its ID across files). ``shift_node_prefixes``
    limits the node prefixes moved (default: every prefix of the queue's node column)."""
    keep_jobs = set(keep_jobs)
    offset = random_time_offset(rng)
    known_jobs = known_jobs if known_jobs is not None else {}
    prefixes = (
        set(shift_node_prefixes)
        if shift_node_prefixes is not None
        else set().union(*(queue_node_prefixes(t) for k, t in files.items() if k.startswith("queue/")))
    )
    numbers: dict[str, list[str]] = {p: [] for p in prefixes}
    for text in files.values():
        for prefix, written in node_numbers(text, prefixes).items():
            numbers[prefix].extend(written)
    nodes = node_offsets(numbers, rng)
    out: dict[str, str] = {}
    for key, text in files.items():
        if key.startswith("queue/"):
            ids = queue_job_ids(text)
            mapping = job_id_mapping(ids, rng, keep=keep_jobs, known=known_jobs)
            known_jobs.update({i: n for i, n in mapping.items() if i not in keep_jobs})
            text = renumber_jobs(text, mapping)
        if key.startswith("gpu/"):
            text = renumber_pids(text, rng)
        out[key] = shift_nodes(shift_times(text, offset), nodes)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("servers", nargs="*", help="limit to these servers (default: all configured)")
    ap.add_argument("--redact", action="store_true", help="rewrite usernames/accounts/job names (required to commit)")
    ap.add_argument("--list", action="store_true", help="print the commands that would run, probe nothing")
    ap.add_argument("--category", help="comma-separated subset of queue,nodes,gpu,disk,budget")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--out", type=Path, help="where the files go (default with --redact: tests/fixtures)")
    ap.add_argument("--raw-dir", type=Path, help="also keep the unredacted replies here (must be outside the repo)")
    ap.add_argument("--rename", type=Path, metavar="FILE", help="old<TAB>new names to replace (must be outside the repo)")
    args = ap.parse_args()

    repo = FIXTURES.parent.parent
    if args.out is None and args.redact:
        args.out = FIXTURES
    if not args.list:
        if not args.redact and (args.out is None or args.out.resolve().is_relative_to(repo)):
            print("without --redact the files are unredacted: pass --out <a directory outside the repo>", file=sys.stderr)
            return 1
        if args.raw_dir is not None and args.raw_dir.resolve().is_relative_to(repo):
            print("--raw-dir must be outside the repo", file=sys.stderr)
            return 1
    renames: list[tuple[str, str]] = []
    if args.rename is not None:
        if args.rename.resolve().is_relative_to(repo):
            print("--rename FILE must be outside the repo: it maps the invented names back to real ones", file=sys.stderr)
            return 1
        try:
            renames = load_renames(args.rename)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            print(f"--rename: {exc}", file=sys.stderr)
            return 1

    clusters = [c for c in config.load_clusters() if not args.servers or c.name in args.servers]
    if not clusters:
        print("no matching server in the registry", file=sys.stderr)
        return 1

    wanted = set((args.category or "").split(",")) if args.category else None
    jobs = [(cfg, *p) for cfg in clusters for p in probes_for(cfg) if wanted is None or p[0] in wanted]
    if args.list:
        for cfg, category, stem, cmd in jobs:
            print(f"{category}/{stem}.txt  <- {cfg.ssh or 'local'}: {cmd[:110]}")
        return 0

    red = Redactor()
    seed_from_configs(red, clusters)
    recorded: list[tuple[Path, str]] = []
    by_server: dict[str, list[int]] = {}  # server -> indexes into ``recorded``
    failed = []
    budget_probed: set[str] = set()
    for cfg, category, stem, cmd in jobs:
        if category == "budget":
            # Site quota tools are rate-limited: Meluxina's myquota, called again within 10 s, prints
            # an error line on stderr, nothing on stdout, and exits 1. A second budget command on the
            # same server therefore waits for the server's budget interval.
            if cfg.name in budget_probed:
                print(f"  waiting {cfg.budget_min_interval:g}s — {cfg.name}'s quota tool is rate-limited")
                time.sleep(cfg.budget_min_interval)
            budget_probed.add(cfg.name)
        res = ssh.run(config.ssh_alias(cfg), cmd, timeout=args.timeout)
        text = res.stdout if res.stdout.strip() else res.stderr
        if category == "queue":
            text = "\n".join(line.removesuffix(f"|{RECORD_NONCE}") for line in text.split("\n"))
        if not res.ok and not res.stdout.strip():
            failed.append(f"{stem}: rc={res.rc} {res.error_line}")
            continue
        if args.raw_dir is not None:
            (args.raw_dir / category).mkdir(parents=True, exist_ok=True)
            (args.raw_dir / category / f"{stem}.txt").write_text(text)
        if args.redact:
            harvest(red, category, text)
            if category == "queue":
                text = redact_queue(red, text)
        by_server.setdefault(cfg.name, []).append(len(recorded))
        recorded.append((args.out / category / f"{stem}.txt", text))
        print(f"probed {category}/{stem}.txt  ({len(text)} bytes, {res.elapsed_s:.1f}s)")

    # Written only now, each file once: with --redact, a username learned from the last server is
    # also scrubbed from the first server's file before anything reaches the disk.
    if args.redact:
        # The system's random source, and nothing is kept: the offsets and mappings die with the run.
        rng, known_jobs = random.SystemRandom(), {}
        recorded = [(path, red.apply(text)) for path, text in recorded]
        for indexes in by_server.values():
            texts = {f"{recorded[i][0].parent.name}/{recorded[i][0].name}": recorded[i][1] for i in indexes}
            for i, text in zip(indexes, anonymize_recording(texts, rng, known_jobs=known_jobs).values(), strict=True):
                recorded[i] = (recorded[i][0], text)
    for path, text in recorded:
        if renames:
            text, path = rename(text, renames), path.with_name(rename(path.name, renames))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"recorded {path}")

    if args.redact:
        print("\nRedaction mapping (printed to stderr only; do not commit it):", file=sys.stderr)
        print(red.report() or "  (nothing matched)", file=sys.stderr)
        print("\nRead every file before committing: raw site output can carry logins, paths and", file=sys.stderr)
        print("node names this mapping never saw.", file=sys.stderr)
    else:
        print(f"\nwarning: recorded unredacted output into {args.out}. Do not commit these files.", file=sys.stderr)

    for f in failed:
        print(f"skipped {f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
