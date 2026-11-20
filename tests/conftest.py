"""Shared test setup.

The whole suite is offline and stays that way: an autouse fixture replaces ``probes.ssh.run`` —
the single function in the package that spawns a subprocess — with one that fails the test. A test
that needs probe output monkeypatches it again with a fake that serves recorded fixture text, so
"did this test accidentally reach a real server?" is answered by construction rather than by
discipline.
"""

import re
import shlex
from pathlib import Path

import pytest

from compute import cache, config
from compute.probes import batch, gpu, ssh

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE_CLUSTERS = FIXTURES / "clusters"
GOLDEN = Path(__file__).parent / "golden"

#: How the batched command is taken apart again — the test-side mirror of ``probes.batch.combine``.
_BATCH_RE = re.compile(r"(?:^|; )echo (@@COMPUTE:[A-Z0-9_]+:[0-9a-f]+@@); \( eval ")
_NONCE_RE = re.compile(r"@@COMPUTE:[A-Z0-9_]+:([0-9a-f]+)@@")


def nonce_of(command: str) -> str:
    """The nonce of a batched command, as the remote shell would echo it back."""
    return _NONCE_RE.search(command).group(1)


def terminate_queue(text: str, nonce: str) -> str:
    """A queue reply as the real command prints it: every job row ends in ``|<nonce>``.

    The recorded fixtures predate the terminator, so the tests add it here instead of the fixture
    files carrying it; rows are the lines after ``@@ALL``."""
    out, section = [], ""
    for line in text.splitlines():
        if line.strip() in ("@@ME", "@@ALL"):
            section = line.strip()
        elif section == "@@ALL" and line.strip():
            line = f"{line}|{nonce}"
        out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


_TERMINATOR_RE = re.compile(r"SQUEUE_FORMAT='[^']*%j\|([0-9a-f]+)'")


def queue_nonce_of(command: str) -> str:
    """The row terminator of a queue command (what the remote ``squeue`` would end each row with)."""
    return _TERMINATOR_RE.search(command).group(1)


def probe_kind(command: str) -> str:
    """Which probe a command is, recognized by the shape of the real ones."""
    if command.startswith("date +"):
        return "queue"
    if command.startswith("sinfo"):
        return "nodes"
    if command == gpu.MYPROCS:
        return "procs"
    if command == gpu.GPU_PROBE:
        return "cards"
    if command.startswith("df -h"):
        return "disk"
    return "budget"


def batched_sections(command: str) -> list[tuple[str, str]] | None:
    """``[(section, sub-command)]`` for a batched command, ``None`` when it is a plain single one."""
    parts = _BATCH_RE.split(command)
    if len(parts) < 3:
        return None
    out = []
    nonce = nonce_of(command)
    for marker, body in zip(parts[1::2], parts[2::2], strict=True):
        name = batch.section_of(marker, nonce) or "?"
        suffix = f" ); _compute_rc=$?; printf '\\n@@COMPUTE_RC:{name.upper()}:{nonce}:%s@@\\n' \"$_compute_rc\""
        quoted, found, _rest = body.partition(suffix)
        words = shlex.split(quoted) if found else []
        if len(words) != 1:
            return None
        out.append((name, words[0]))
    return out


class FakeFleet:
    """A remote shell made of recorded fixtures.

    It answers a batched command the way the shell on the other end does (run each section, echo its
    marker in front), so the same routing table serves both transports and the ``--no-batch``
    equivalence test compares two real replies rather than two hand-written ones.

    An alias with no routes at all is a host that is down: the whole ssh call fails, which is what
    makes ``reachable=False`` mean the same thing here as it does live. An alias with routes but no
    entry for one probe is a host where that one tool printed nothing.
    """

    def __init__(self, probe_text, routes: dict[tuple[str, str], str]):
        self._load = probe_text
        self.routes = routes
        self.calls: list[tuple[str | None, str]] = []  # ssh round-trips
        self.sections: list[tuple[str | None, str]] = []  # probes served, batched or not
        self.timeout_on: set[str] = set()
        self.rc_on: dict[tuple[str | None, str], int] = {}

    def _serve(self, alias, command: str) -> str:
        kind = probe_kind(command)
        self.sections.append((alias, kind))
        path = self.routes.get((alias, kind))
        # Through the real transport's decoding, as every byte from a server is.
        text = ssh._decode(self._load(path).encode()) if path else ""
        if kind == "queue" and text:  # the real command ends each row with its own nonce
            text = terminate_queue(text, queue_nonce_of(command))
        return text

    def run(self, alias, command, *, timeout=25.0, cancel_event=None):
        self.calls.append((alias, command))
        if alias in self.timeout_on:
            return ssh.ProbeResult(rc=ssh.RC_TIMEOUT, elapsed_s=timeout, timed_out=True)
        if not any(a == alias for a, _ in self.routes):
            return ssh.ProbeResult(rc=255, stderr=f"ssh: connect to host {alias} port 22: Connection refused\n")
        sections = batched_sections(command)
        if sections is None:
            kind = probe_kind(command)
            return ssh.ProbeResult(rc=self.rc_on.get((alias, kind), 0), stdout=self._serve(alias, command), elapsed_s=0.01)
        out = []
        nonce = nonce_of(command)
        for name, sub in sections:
            out.append(batch.marker(name, nonce))
            text = self._serve(alias, sub).strip("\n")
            if text:
                out.append(text)
            out.append(batch.status_marker(name, self.rc_on.get((alias, probe_kind(sub)), 0), nonce))
        return ssh.ProbeResult(rc=0, stdout="\n".join(out) + "\n", elapsed_s=0.01)

    def count(self, alias: str, kind: str) -> int:
        """How many times that probe was served (batched or not)."""
        return sum(1 for a, k in self.sections if a == alias and k == kind)

    def round_trips(self, alias: str) -> int:
        """How many ssh calls the server cost."""
        return sum(1 for a, _ in self.calls if a == alias)


def pytest_addoption(parser):
    parser.addoption(
        "--update-golden",
        action="store_true",
        default=False,
        help="rewrite tests/golden/*.txt from the current renderer instead of asserting against them",
    )


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Arm the network guard for every test in the suite."""

    def _refuse(alias, command, **kwargs):
        raise AssertionError(
            f"offline test suite: something tried to run a command on {alias!r} "
            f"({command[:60]!r}...). Monkeypatch compute.probes.ssh.run with a fixture-backed fake."
        )

    monkeypatch.setattr(ssh, "run", _refuse)


@pytest.fixture(autouse=True)
def no_local_auth(monkeypatch):
    """Keep the suite out of the real ``~/.ssh/config``: the local auth precheck answers ``unknown``,
    which is what it says on a machine with no master and no certificate configured. A test that
    wants another answer monkeypatches ``ssh.local_auth`` again on top of this."""
    monkeypatch.setattr(ssh, "local_auth", lambda alias, **_kwargs: ssh.AUTH_UNKNOWN)
    monkeypatch.setattr(ssh, "local_auth_since", lambda alias, **_kwargs: None)


@pytest.fixture(autouse=True)
def no_local_services(monkeypatch, tmp_path):
    """Keep ``hpc doctor`` out of this machine's setup: no user systemd manager to ask (which reads as
    "no timer installed"), no installed units, no certificate expiry, no directory of the job-submission skill.
    A test of one of those checks monkeypatches the same name again on top of this."""
    from compute import doctor, skillimport

    monkeypatch.setattr(ssh, "systemctl_user", lambda *args: None)
    monkeypatch.setattr(ssh, "local_auth_expires", lambda alias, **_kwargs: None)
    monkeypatch.setattr(doctor, "unit_dir", lambda: tmp_path / "no-systemd-units")
    monkeypatch.setenv(skillimport.SKILL_ENV, str(tmp_path / "no-skill-clusters"))


@pytest.fixture(autouse=True)
def private_state_dir(monkeypatch, tmp_path):
    """Point the state directory at the test's own: a collected budget appends to
    ``budget_history.jsonl`` there and the burn rate is read back from it, so without this a test that
    only collects would write into, and read from, the real ``~/.local/state/compute``. A test that
    wants a particular directory sets ``cache.STATE_ENV`` again on top of this."""
    monkeypatch.setenv(cache.STATE_ENV, str(tmp_path / "state-home"))


@pytest.fixture(autouse=True)
def no_shell_startup_files(monkeypatch):
    """Keep the developer's and the CI runner's shell start-up files out of every shell a test starts.

    A non-interactive bash reads the file named by ``BASH_ENV``, and a POSIX ``sh`` the one named by
    ``ENV``; some CI systems set ``BASH_ENV``. Anything such a file prints would land in a probe's
    output. zsh reads ``~/.zshenv`` regardless, so the tests start it with ``-f``.
    """
    monkeypatch.delenv("BASH_ENV", raising=False)
    monkeypatch.delenv("ENV", raising=False)


@pytest.fixture(autouse=True)
def neutral_hostname(monkeypatch):
    """Pin hostname detection to a name no fixture cluster uses.

    The fixture registry has servers named elm and oak, and a machine running the suite may have
    either name: without this pin, `is_local` would flip their rows to a local probe there and the
    same test would route differently per machine. Tests of the detection monkeypatch
    ``config.local_hostnames`` (or ``gethostname``) again on top of this.
    """
    # Clearing at setup (not teardown) is what makes this safe: a test may replace the whole
    # `local_hostnames` attribute with a bare lambda, and the shared function-scoped monkeypatch
    # only restores it after this fixture's teardown would have run.
    monkeypatch.setattr(config.socket, "gethostname", lambda: "offline-test-host")
    config.local_hostnames.cache_clear()


@pytest.fixture
def fixture_dir() -> Path:
    """The fixture registry, ``tests/fixtures/clusters``."""
    return FIXTURE_CLUSTERS


@pytest.fixture
def golden(request):
    """Compare rendered text against ``tests/golden/<name>``.

    The golden files are the "the view still looks right" test, so they are only ever rewritten on
    purpose: ``uv run --group dev pytest --update-golden`` — then read the diff before committing.
    """
    update = request.config.getoption("--update-golden")

    def _check(name: str, text: str) -> None:
        path = GOLDEN / name
        if update:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text + "\n")
            return
        assert path.is_file(), f"missing golden file {path} — run pytest --update-golden to create it"
        assert text + "\n" == path.read_text(), f"rendered output differs from {path}"

    return _check


@pytest.fixture
def probe_text():
    """Load a recorded probe fixture, e.g. ``probe_text("queue/vale_queue.txt")``."""

    def _load(relative: str) -> str:
        return (FIXTURES / relative).read_text()

    return _load
