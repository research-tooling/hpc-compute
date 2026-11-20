"""No personal or grant-identifying data in the files the repository ships.

These checks need no private list: they look for the shapes such data has (a login under ``/home``,
a grant ID, an address) and accept only the placeholders and redacted forms the repository uses on
purpose. Names of machines that are not public cannot be recognized by shape; those are checked
against a private list with ``scripts/check_leaks.py``.

The files are the tracked ones (``git ls-files``) when the tree is a git checkout, and every file
under the root otherwise (an sdist has no ``.git``).
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

from compute.probes import slurm

ROOT = Path(__file__).resolve().parent.parent
QUEUE = ROOT / "tests" / "fixtures" / "queue"

#: Never searched: a lock file of public packages (its hashes and versions are not data of ours), and
#: this file, whose last test holds a line of each shape on purpose.
SKIPPED = {"uv.lock", Path(__file__).name}
#: Directories the tree walk leaves out: tool state and local scratch, none of it shipped.
UNSHIPPED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "build",
    "dist",
    "logs",
}

#: The redacted forms ``scripts/record_fixtures.py --redact`` writes, plus the hand-written ones the
#: fixture README lists (``proj1acct`` / ``proj2acct``, the converted queues' ``acct9``/``user9``/``job9``).
REDACTED = {
    "account": re.compile(r"acct\d+|p\d+|proj\d+acct"),
    "user": re.compile(r"user\d+"),
    "name": re.compile(r"job\d+"),
}

#: What may follow ``/home/``: the recipes' placeholders, the redacted user and project forms, the
#: skill fixtures' invented accounts, the recorder test's synthetic login, a ``{account}`` template,
#: and the one-letter path of the YAML quoting test in ``tests/test_add.py``.
HOME_ALLOWED = re.compile(
    r"(?:YOUR-USER|YOUR-PROJECT|user\d+|users/user\d+|p\d+|q900\d{3}|secretlogin|\{account\}|a)(?![\w-])"
)
HOME = re.compile(r"/home/(?=[\w{-])")

#: Grant IDs of the shapes EuroHPC sites hand out: a ``p20`` project number, and the
#: ``ehpc-<call>-<year>d<month>-<n>`` project and its ``d<year>d<month>-<n>`` group. The redacted
#: forms (``pN``, ``acctN``) and the invented IDs of the fixtures (``p777777``, ``q900100``) differ in shape.
GRANT_IDS = [
    re.compile(r"(?<![\w-])p20\d{4}(?![\w-])"),
    re.compile(r"(?<![\w-])e?ehpc-[a-z]+-\d{4}d\d{2}-\d+", re.IGNORECASE),
    re.compile(r"(?<![\w-])d\d{4}d\d{2}-\d+", re.IGNORECASE),
]

IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d]|\.\d)")
#: Loopback and wildcard binds, a carrier-grade NAT example address in the serve docs and tests, and
#: the redacted NFS server of ``tests/fixtures/disk/elm_df.txt``.
IPV4_ALLOWED = {"127.0.0.0", "127.0.0.1", "127.0.0.2", "0.0.0.0", "000.000.000.000", "100.64.1.2", "10.0.0.1"}

EMAIL = re.compile(r"([A-Za-z0-9._%+-]+)@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})")
EMAIL_DOMAINS_ALLOWED = re.compile(r"(?:.+\.)?example\.[a-z]+|openssh\.com|users\.noreply\.github\.com", re.IGNORECASE)
#: ``login@host`` in an ssh message or a git remote, with a placeholder login: not an address.
EMAIL_LOGINS_ALLOWED = re.compile(r"user\d*|cm-user\d+|git")


def _shipped_files() -> list[Path]:
    if (ROOT / ".git").exists():
        listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        paths = [ROOT / name for name in listed.split("\0") if name]
    else:
        paths = []
        for directory, subdirs, files in os.walk(ROOT):
            subdirs[:] = [d for d in subdirs if d not in UNSHIPPED_DIRS and not d.endswith(".egg-info")]
            paths += [Path(directory) / name for name in files]
    return [path for path in paths if path.name not in SKIPPED and path.is_file()]


def _text_lines() -> list[tuple[str, int, str]]:
    out = []
    for path in _shipped_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # a binary file
        rel = path.relative_to(ROOT).as_posix()
        out += [(rel, number, line) for number, line in enumerate(text.splitlines(), 1)]
    return out


@pytest.fixture(scope="module")
def lines() -> list[tuple[str, int, str]]:
    return _text_lines()


def test_the_scan_sees_the_fixtures_and_the_sources(lines):
    files = {rel for rel, _, _ in lines}
    assert "tests/fixtures/README.md" in files and "src/compute/cli.py" in files and len(files) > 50


def test_the_queue_fixtures_hold_only_redacted_users_accounts_and_job_names():
    fields = slurm._QUEUE_FIELDS
    columns = {name: fields.index(name) for name in REDACTED}
    seen, bad = 0, []
    for path in sorted(QUEUE.glob("*.txt")):
        section = ""
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip() in ("@@ME", "@@ALL"):
                section = line.strip()
            elif section == "@@ME" and line.strip() and not REDACTED["user"].fullmatch(line.strip()):
                bad.append(f"{path.name}:{number}: @@ME")
            elif section == "@@ALL" and line.strip():
                cells = line.split("|", len(fields) - 1)
                assert len(cells) == len(fields), f"{path.name}:{number}: not a queue row"
                seen += 1
                bad += [
                    f"{path.name}:{number}: {name}"
                    for name, i in columns.items()
                    if not REDACTED[name].fullmatch(cells[i].strip())
                ]
    assert seen > 100  # the rows were read, not skipped
    assert bad == []


def test_no_home_directory_names_a_real_login(lines):
    hits = [
        f"{rel}:{number}"
        for rel, number, line in lines
        for match in HOME.finditer(line)
        if not HOME_ALLOWED.match(line, match.end())
    ]
    assert hits == []


def test_no_grant_id_of_a_real_shape(lines):
    hits = [f"{rel}:{number}" for rel, number, line in lines if any(pattern.search(line) for pattern in GRANT_IDS)]
    assert hits == []


def test_no_ip_address_but_the_documented_examples(lines):
    hits = [
        f"{rel}:{number}: {address}"
        for rel, number, line in lines
        for address in IPV4.findall(line)
        if address not in IPV4_ALLOWED
    ]
    assert hits == []


def test_no_email_address_but_example_and_placeholder_ones(lines):
    hits = [
        f"{rel}:{number}"
        for rel, number, line in lines
        for login, domain in EMAIL.findall(line)
        if not EMAIL_DOMAINS_ALLOWED.fullmatch(domain) and not EMAIL_LOGINS_ALLOWED.fullmatch(login)
    ]
    assert hits == []


def test_the_shape_checks_catch_what_they_are_for():
    """Each check on a line it must flag, so an allow-list that grew too wide shows up here."""
    assert not HOME_ALLOWED.match("/home/jdoe/x", HOME.search("/home/jdoe/x").end())
    assert HOME_ALLOWED.match("/home/user12/x", HOME.search("/home/user12/x").end())
    assert any(p.search("account=p201999 used=1") for p in GRANT_IDS)
    assert any(p.search("-A ehpc-dev-2031d01-007") for p in GRANT_IDS)
    assert not any(p.search("p1 p777777 q900100 acct2") for p in GRANT_IDS)
    assert IPV4.findall("server 192.0.2.7: down") == ["192.0.2.7"]
    assert IPV4.findall("version 1.2.3") == []
    assert [d for _, d in EMAIL.findall("mail jane.doe@mail.example.org") if not EMAIL_DOMAINS_ALLOWED.fullmatch(d)] == []
    assert [d for _, d in EMAIL.findall("mail jane.doe@somewhere.org") if not EMAIL_DOMAINS_ALLOWED.fullmatch(d)] == [
        "somewhere.org"
    ]
