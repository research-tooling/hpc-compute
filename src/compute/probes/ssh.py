"""The one module that talks to another machine. Everything else here is pure.

Two rules keep a probe from blocking the tool:

* ``BatchMode=yes``: never prompt. A host whose key or short-lived login certificate has lapsed
  must fail in milliseconds, not wait at a password prompt.
* a subprocess timeout: ``ConnectTimeout`` bounds the *connection*, not the command, and a wedged
  remote tool (a rate-limited quota tool, a ``df`` hung on NFS) would hang the tool without one.

``ServerAliveInterval``/``ServerAliveCountMax`` cover the third case: a connection that neither
completes nor drops (a VPN that goes down mid-command). ssh then gives up after ~15 s on its own, so
the subprocess timeout stays the backstop rather than the primary mechanism.

``local_auth`` is the part that does not talk to another machine: it asks the local ssh tools
whether a login to an alias can work at all (is the multiplexing master's socket there, has the
login certificate expired), so a site whose authentication has lapsed is not sent a login that is
known to fail. It lives here because it starts a subprocess, and this is the one module that may.
"""

from __future__ import annotations

import os
import re
import selectors
import signal
import stat
import subprocess
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from typing import Literal

#: The options every probe connects with: batch mode, a connect timeout, the two keepalive options, the two that
#: switch forwarding off, and the three that switch off what ``~/.ssh/config`` may set for interactive use. A
#: probe needs neither the agent nor a port on the login node (``ForwardAgent yes``, ``LocalForward``); a
#: ``RemoteCommand`` (``tmux attach``) would make ssh refuse the probe's own command, ``RequestTTY force``
#: would mix terminal control output into the reply, and a ``LocalCommand`` would run on this machine.
SSH_BASE = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=10",
    "-o",
    "ServerAliveInterval=5",
    "-o",
    "ServerAliveCountMax=3",
    "-o",
    "ForwardAgent=no",
    "-o",
    "ClearAllForwardings=yes",
    "-o",
    "RemoteCommand=none",
    "-T",
    "-o",
    "PermitLocalCommand=no",
]

#: The ONLY command text that reaches the remote side (and the local ``bash -c``): it reads the script
#: from stdin and evaluates it. The script travels as stdin, never as an argument, because an argument
#: is readable by every user on a shared login node (``/proc/<pid>/cmdline``, ``ps``) and the script
#: holds the call's nonce; stdin and the environment are not. ``bash`` is named explicitly so the
#: script runs in one shell whatever the login shell is (bash or zsh run this string unchanged);
#: ``eval`` of a command substitution reads ALL of stdin first, so a command inside the script can
#: never consume the rest of the script and finds stdin at EOF.
REMOTE_COMMAND = "bash -c 'eval \"$(cat)\"'"
#: The same reader as an argv, for a run on this machine (``alias`` None).
LOCAL_ARGV = ["bash", "-c", 'eval "$(cat)"']

#: How long an idle master opened by ``ssh_multiplex: true`` stays up: twice the 60 s watch interval.
CONTROL_PERSIST_S = 120
#: The master's socket: ``%C`` is ssh's own hash of (local host, remote host, port, user), 40 hex
#: characters. The name carries no host or user name and belongs to this tool alone.
CONTROL_NAME = "hpc-cm-%C"
#: A unix socket path holds 104 bytes on the BSDs and macOS (108 on Linux). ssh binds the master to
#: the path plus a 17-character temporary suffix first, so that is counted in.
SOCKET_PATH_MAX = 104
_CONTROL_EXPANDED_LEN = len("hpc-cm-") + 40 + 17

#: The ssh aliases whose cluster file sets ``ssh_multiplex: true``. ``config.load_clusters`` writes it.
_multiplex: frozenset[str] = frozenset()

#: What ``timeout(1)`` reports for a killed command; reused so a timeout is distinguishable from
#: a real remote exit status.
RC_TIMEOUT = 124
#: The command could not be started at all (no ssh binary, bad argv).
RC_NO_EXEC = 127
#: A caller requested cancellation while the owned process was still running.
RC_CANCELLED = 130


@dataclass(slots=True)
class ProbeResult:
    """One command's outcome. ``elapsed_s`` is wall time including the ssh handshake."""

    rc: int
    stdout: str = ""
    stderr: str = ""
    elapsed_s: float = 0.0
    timed_out: bool = False
    cancelled: bool = False
    no_exec: bool = False
    output_exceeded: bool = False

    @property
    def ok(self) -> bool:
        return self.rc == 0 and not self.timed_out

    @property
    def text(self) -> str:
        """The output a parser gets: stdout on success, stderr on failure.

        Blank lines are trimmed top and bottom but each line keeps its own indentation: a plain
        ``.strip()`` would remove the first line's leading padding and misalign the first row of any
        table a site tool printed.
        """
        out = self.stdout if self.rc == 0 else (self.stderr or self.stdout)
        return out.strip("\n").rstrip()

    @property
    def error_line(self) -> str:
        """First non-empty stderr line — what to put in ``ServerSnapshot.error``."""
        lines = [line.strip() for line in self.stderr.splitlines() if line.strip()]
        detail = lines[0] if lines else ""
        survivor = next((line for line in lines if "survived TERM" in line), "")
        if self.timed_out:
            base = f"timed out after {self.elapsed_s:.0f}s"
            return f"{base}; {survivor}" if survivor else base
        if self.cancelled:
            suffix = survivor or detail
            return f"cancelled; {suffix}" if suffix else "cancelled"
        if detail:
            return detail
        return f"exit {self.rc}" if self.rc else ""


#: Terminal escape sequences: CSI (color, cursor movement), the string commands OSC, DCS, SOS, PM
#: and APC (window title, hyperlinks) up to their terminator or the end of the line, and any other
#: ESC sequence; each in its 7-bit form and, where one exists, its 8-bit C1 form. An unterminated
#: string command ends at the line end, so it cannot swallow the lines and section markers after it.
_ESCAPE_RE = re.compile(
    r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]?"
    r"|(?:\x1b[\]PX^_]|[\x9d\x90\x98\x9e\x9f])[^\x07\x1b\x9c\n]*(?:\x07|\x1b\\|\x9c)?"
    r"|\x1b[ -/]*[0-~]?"
)
#: Bidirectional formatting characters (Unicode category ``Cf``): printed, they reorder the text after
#: them. U+061C, U+200E, U+200F, U+202A-U+202E and U+2066-U+2069, by code point so the source holds none
#: of them. ``config.has_control`` reads the same set for the values of a cluster file.
BIDI_CONTROLS = frozenset(map(chr, (0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A))))
#: C0 and C1 control characters, DEL and the bidirectional formatting characters, except tab and newline.
_CONTROL_RE = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f" + "".join(sorted(BIDI_CONTROLS)) + "]")


def _decode(raw: bytes | None) -> str:
    """Text that came from a probe, safe to store and print.

    This is where every byte from another machine enters the program, so it is the one place that
    removes what a terminal would act on: a job name with a carriage return, an escape sequence or a
    right-to-left override would otherwise overwrite, recolor or reorder the views that print it.
    Line ends become ``\\n`` and a tab a space, which the table layout can measure.
    """
    # errors="replace": remote tools emit progress bars and latin-1 accents; a strict decode would
    # crash the views on one bad byte from one host.
    text = (raw or b"").decode(errors="replace").replace("\r\n", "\n")
    return _CONTROL_RE.sub("", _ESCAPE_RE.sub("", text)).replace("\t", " ")


#: Most bytes of stdout, and of stderr, one probe may print. A login node that streams output (a runaway
#: command, a hostile job name, ``yes``) would otherwise be buffered whole for the full timeout.
MAX_OUTPUT_BYTES = 4 * 1024 * 1024
#: What ``run`` reports when a stream passes ``MAX_OUTPUT_BYTES`` (the same code a timeout uses, so it is
#: not mistaken for a remote exit status); ``ProbeResult.output_exceeded`` tells the two apart.
RC_OUTPUT_LIMIT = RC_TIMEOUT


def _pump(
    proc: subprocess.Popen[bytes],
    out: bytearray,
    err: bytearray,
    *,
    until: float,
    cancel_event: threading.Event | None = None,
    limit: int | None = MAX_OUTPUT_BYTES,
    stdin_data: bytes = b"",
) -> str:
    """Feed ``stdin_data`` to the process, then read both pipes into ``out`` and ``err`` until the process is done or a stop condition holds.

    Returns ``"done"`` (both pipes at EOF and the process exited), ``"timeout"`` (``until`` passed),
    ``"cancelled"`` or ``"over"`` (a stream holds more than ``limit`` bytes; the excess is dropped).
    The input is written from this same loop (the pipe is non-blocking and registered for writing), so a
    process that prints before it has read everything can never deadlock against us; stdin is closed
    after the last byte, or when the process stops reading (a broken pipe is not an error here).
    ``limit=None`` keeps reading but throws away what would not fit, so a stop that is draining a
    process that has just been told to end cannot grow memory either.
    """
    streams = {proc.stdout: out, proc.stderr: err}
    pending = memoryview(stdin_data)
    with selectors.DefaultSelector() as sel:
        if proc.stdin is not None and not proc.stdin.closed:
            if pending:
                os.set_blocking(proc.stdin.fileno(), False)
                sel.register(proc.stdin, selectors.EVENT_WRITE)
            else:
                proc.stdin.close()
        for stream in streams:
            if stream is not None:
                os.set_blocking(stream.fileno(), False)
                sel.register(stream, selectors.EVENT_READ)
        while sel.get_map():
            if cancel_event is not None and cancel_event.is_set():
                return "cancelled"
            remaining = until - time.monotonic()
            if remaining <= 0:
                return "timeout"
            for key, _ in sel.select(timeout=min(0.1, remaining)):
                if key.fileobj is proc.stdin:
                    try:
                        pending = pending[os.write(key.fd, pending[:65536]) :]
                    except BlockingIOError:
                        continue
                    except OSError:  # the process stopped reading (EPIPE): nothing more to send
                        pending = pending[len(pending) :]
                    if not pending:
                        sel.unregister(key.fileobj)
                        proc.stdin.close()
                    continue
                buf = streams[key.fileobj]
                try:
                    chunk = os.read(key.fd, 65536)
                except BlockingIOError:
                    continue
                except OSError:
                    chunk = b""
                if not chunk:
                    sel.unregister(key.fileobj)
                    continue
                room = MAX_OUTPUT_BYTES - len(buf)
                buf += chunk[:room]
                if len(chunk) > room and limit is not None:
                    return "over"
    try:
        proc.wait(timeout=max(0.0, until - time.monotonic()))
    except subprocess.TimeoutExpired:
        return "timeout"
    return "done"


def _stop_owned(
    proc: subprocess.Popen[bytes], out: bytearray, err: bytearray, *, grace_s: float = 1.0
) -> str:
    """Ask the process group ``run`` started to stop, then wait for a bounded grace period.

    ``run`` starts every process in a new session, so its process group ID is its own PID. What the
    process still prints during the grace period is appended to ``out`` and ``err`` (up to the output
    limit). Returns an error line, empty when the process ended.
    """
    process_group = proc.pid
    if proc.stdin is not None:
        try:
            proc.stdin.close()  # whatever script is still unsent is moot
        except OSError:
            pass
    try:
        os.killpg(process_group, 0)
    except ProcessLookupError:
        group_alive = False
    except OSError as exc:
        return f"owned process group could not be verified; TERM not sent: {exc}"
    else:
        group_alive = True
    if group_alive:
        # The fresh session contains only this invocation's shell/ssh and descendants. A reused ssh
        # control process lives outside it and is never signaled. The group is still this call's
        # when its shell leader exits before a child that inherited the output pipes.
        try:
            os.killpg(process_group, signal.SIGTERM)
        except ProcessLookupError:
            pass  # it exited between the existence check and TERM
        except OSError as exc:
            return f"owned process group TERM failed: {exc}"
    if _pump(proc, out, err, until=time.monotonic() + grace_s, limit=None) == "done":
        return ""
    # No stronger signal follows TERM. Closing the pipe handles keeps the caller from holding
    # resources while the surviving process finishes or is handled by its owner.
    if proc.stdout is not None:
        proc.stdout.close()
    if proc.stderr is not None:
        proc.stderr.close()
    return f"process group {process_group} survived TERM"


def run(
    alias: str | None,
    command: str,
    *,
    timeout: float = 25.0,
    cancel_event: threading.Event | None = None,
) -> ProbeResult:
    """Run ``command`` on ``alias`` (or on this machine when ``alias`` is None) and capture it all.

    An unreachable host, a missing ssh, a wedged command all come back as a ``ProbeResult`` so one
    bad server cannot take the other servers' rows down with it. An exception raised while waiting (Ctrl-C)
    stops the process the way a timeout does and is then raised again: the process runs in its own
    session, so nothing else would stop it. Output is read as it arrives and a stream that passes
    ``MAX_OUTPUT_BYTES`` stops the process the way a timeout does and comes back as an error result.
    """
    # "--" ends ssh's own options, so an alias that starts with "-" is a host name and nothing else.
    shared = multiplex_options(alias) if alias and alias in _multiplex else ()
    # ``command`` goes to the process on stdin, so no argv (ours, ssh's, the remote shell's) holds it.
    argv = LOCAL_ARGV if not alias else [*SSH_BASE, *shared, "--", alias, REMOTE_COMMAND]
    started = time.monotonic()
    if cancel_event is not None and cancel_event.is_set():
        return ProbeResult(rc=RC_CANCELLED, elapsed_s=0.0, cancelled=True)
    try:
        # stdin is a pipe of our own, never the caller's: ssh forwards its stdin to the remote command, so
        # one left attached would eat the caller's input (`while read s; do hpc "$s"; done < list`).
        proc = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True
        )
    except OSError as exc:  # ssh not installed, argv too long, ...
        return ProbeResult(rc=RC_NO_EXEC, stderr=str(exc), elapsed_s=time.monotonic() - started, no_exec=True)

    stdout, stderr = bytearray(), bytearray()

    def stopped(rc: int, **why: bool) -> ProbeResult:
        """Stop the process and return what it had printed, with the reason (``why``) set."""
        stop_error = _stop_owned(proc, stdout, stderr)
        detail = _decode(bytes(stderr))
        if stop_error:
            detail = f"{detail.rstrip()}\n{stop_error}".lstrip()
        return ProbeResult(
            rc=rc, stdout=_decode(bytes(stdout)), stderr=detail, elapsed_s=time.monotonic() - started, **why
        )

    try:
        state = _pump(
            proc, stdout, stderr, until=started + max(0.1, timeout), cancel_event=cancel_event, stdin_data=command.encode()
        )
    except BaseException:
        _stop_owned(proc, bytearray(), bytearray())
        raise
    if state == "cancelled":
        return stopped(RC_CANCELLED, cancelled=True)
    if state == "timeout":
        return stopped(RC_TIMEOUT, timed_out=True)
    if state == "over":
        limit_mib = f"{MAX_OUTPUT_BYTES / 2**20:g}"
        result = stopped(RC_OUTPUT_LIMIT, output_exceeded=True)
        result.stderr = f"output exceeded the {limit_mib} MiB limit\n{result.stderr}".rstrip()
        return result
    return ProbeResult(
        rc=proc.returncode,
        stdout=_decode(bytes(stdout)),
        stderr=_decode(bytes(stderr)),
        elapsed_s=time.monotonic() - started,
    )


# --------------------------------------------------------------------------- local auth precheck
#: What the local ssh files say about a login to an alias. ``unknown`` is the default: no master
#: and no certificate configured, or anything about them that could not be read.
AuthState = Literal["valid", "lapsed", "unknown"]
AUTH_VALID: AuthState = "valid"
AUTH_LAPSED: AuthState = "lapsed"
AUTH_UNKNOWN: AuthState = "unknown"

#: Both commands read local files only; one that takes longer than this is broken, not slow.
LOCAL_TIMEOUT_S = 3.0

_VALID_RE = re.compile(r"^\s*Valid:\s*(.+?)\s*$", re.MULTILINE)
_STAMP = r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})"
_FROM_TO_RE = re.compile(rf"^from {_STAMP} to {_STAMP}$")
_BEFORE_RE = re.compile(rf"^before {_STAMP}$")
_AFTER_RE = re.compile(rf"^after {_STAMP}$")


def parse_config(text: str) -> dict[str, list[str]]:
    """``ssh -G`` output as keyword -> values. One ``keyword value`` per line, the keyword in lower
    case; a keyword that may be given several times (``identityfile``, ``certificatefile``) repeats."""
    options: dict[str, list[str]] = {}
    for line in text.splitlines():
        keyword, _, value = line.strip().partition(" ")
        if keyword and value.strip():
            options.setdefault(keyword.lower(), []).append(value.strip())
    return options


def cert_validity(text: str, now: datetime) -> AuthState:
    """Read the ``Valid:`` line of ``ssh-keygen -L``: ``from <ts> to <ts>``, ``before <ts>``,
    ``after <ts>`` or ``forever``, timestamps in local time. ``now`` is naive local time too.

    A certificate that is not valid yet is ``unknown``, not ``lapsed``: renewing would not help, and
    the likelier explanation is a clock that is off.
    """
    found = _VALID_RE.search(text)
    if found is None:
        return AUTH_UNKNOWN
    span = found.group(1)
    if span == "forever":
        return AUTH_VALID
    try:
        if match := _FROM_TO_RE.match(span):
            start, end = (datetime.fromisoformat(stamp) for stamp in match.groups())
        elif match := _BEFORE_RE.match(span):
            start, end = None, datetime.fromisoformat(match.group(1))
        elif match := _AFTER_RE.match(span):
            start, end = datetime.fromisoformat(match.group(1)), None
        else:
            return AUTH_UNKNOWN
    except ValueError:
        return AUTH_UNKNOWN
    if end is not None and now >= end:
        return AUTH_LAPSED
    if start is not None and now < start:
        return AUTH_UNKNOWN
    return AUTH_VALID


def _local(argv: list[str]) -> str | None:
    """Stdout of a local command that opens no connection, or ``None`` when it failed in any way."""
    done = subprocess.run(argv, capture_output=True, stdin=subprocess.DEVNULL, timeout=LOCAL_TIMEOUT_S, check=False)
    return _decode(done.stdout) if done.returncode == 0 else None


def _host_config(alias: str) -> dict[str, list[str]] | None:
    """What ``ssh -G`` prints for ``alias`` (the configuration ssh would use, without connecting)."""
    text = _local(["ssh", "-G", "--", alias])
    return None if text is None else parse_config(text)


def _own_control_path(options: dict[str, list[str]]) -> str | None:
    """The ``ControlPath`` the user's own ssh configuration sets for a host, if it sets one."""
    return next((path for path in options.get("controlpath", []) if path.lower() != "none"), None)


def _certificates(options: dict[str, list[str]]) -> list[tuple[str, str | None]]:
    """``(path, listing)`` for every ``certificatefile`` ssh would offer: what ``ssh-keygen -L`` prints
    for it, or ``None`` for a file that is not there or could not be listed."""
    found = []
    for listed in options.get("certificatefile", []):
        path = os.path.expanduser(listed)  # this one is printed as written, tilde included
        found.append((path, _local(["ssh-keygen", "-L", "-f", path]) if os.path.isfile(path) else None))
    return found


def local_auth(alias: str, *, now: datetime | None = None) -> AuthState:
    """Whether a login to ``alias`` can work, judged from this machine alone. No network, never raises.

    ``ssh -G`` prints the configuration ssh would use, without connecting. Two setups can be judged:

    * a ``controlpath`` (a master the user opens by hand, with a one-time password): the socket file
      is there or it is not. The master is not asked (no ``ssh -O check``), so a socket
      whose master has died still reads ``valid`` — the failure backoff covers that case.
    * a ``certificatefile`` (a short-lived login certificate): ``ssh-keygen -L`` prints its validity.

    Anything else — neither configured, a missing or unreadable certificate, a failed command — is
    ``unknown``, and the caller falls back to what the last real attempts showed.
    """
    try:
        options = _host_config(alias)
        if options is None:
            return AUTH_UNKNOWN
        control = _own_control_path(options)
        if control is not None:
            # ``ssh -G`` prints the path with its tokens (%h, %p, %r) and the tilde already expanded.
            return AUTH_VALID if os.path.exists(os.path.expanduser(control)) else AUTH_LAPSED
        clock = now or datetime.now()
        states = [
            cert_validity(listing, clock) if listing is not None else AUTH_UNKNOWN for _path, listing in _certificates(options)
        ]
        if AUTH_VALID in states:
            return AUTH_VALID
        return AUTH_LAPSED if states and all(state == AUTH_LAPSED for state in states) else AUTH_UNKNOWN
    except Exception:  # noqa: BLE001 — a precheck that cannot tell must say so, never stop a probe
        return AUTH_UNKNOWN


def local_auth_since(alias: str, *, now: datetime | None = None) -> float | None:
    """Epoch second since which this machine holds the login ``local_auth`` calls ``valid``: the
    modification time of the master socket, or of the newest certificate file that is valid now.

    The probe gate compares it with the last denied login: a socket or certificate written after that
    denial is one the site has not refused yet. The file's own time is used, not the certificate's
    ``Valid: from``, which is printed in naive local time and backdated by the issuer. ``None`` when
    there is nothing valid or it could not be read. No network, never raises.
    """
    try:
        options = _host_config(alias)
        if options is None:
            return None
        control = _own_control_path(options)
        if control is not None:
            path = os.path.expanduser(control)
            return os.stat(path).st_mtime if os.path.exists(path) else None
        clock = now or datetime.now()
        stamps = [
            os.stat(path).st_mtime
            for path, listing in _certificates(options)
            if listing is not None and cert_validity(listing, clock) == AUTH_VALID
        ]
        return max(stamps) if stamps else None
    except Exception:  # noqa: BLE001 — same rule as ``local_auth``
        return None


def cert_expires(text: str) -> datetime | None:
    """The end of the ``Valid:`` span ``ssh-keygen -L`` prints, in naive local time as printed.
    ``None`` for ``forever``, a span with no end, or a line that cannot be read."""
    found = _VALID_RE.search(text)
    match = (_FROM_TO_RE.match(found.group(1)) or _BEFORE_RE.match(found.group(1))) if found is not None else None
    try:
        return datetime.fromisoformat(match.groups()[-1]) if match is not None else None
    except ValueError:
        return None


def local_auth_expires(alias: str, *, now: datetime | None = None) -> datetime | None:
    """When the login certificate for ``alias`` stops working (naive local time), for ``hpc doctor``.

    The latest end among the certificates that are valid now. ``None`` for every other setup — a
    master socket, no certificate, none valid, one that never expires — and for anything that could
    not be read. No network, never raises; the same two local commands as ``local_auth``.
    """
    try:
        options = _host_config(alias)
        if options is None or _own_control_path(options) is not None:
            return None
        clock = now or datetime.now()
        ends = [
            cert_expires(listing)
            for _path, listing in _certificates(options)
            if listing is not None and cert_validity(listing, clock) == AUTH_VALID
        ]
        return None if not ends or None in ends else max(end for end in ends if end is not None)
    except Exception:  # noqa: BLE001 — same rule as ``local_auth``
        return None


# --------------------------------------------------------------------------- local service manager
#: The ``systemctl`` verbs this tool may run: both only read the user manager's state.
_SYSTEMCTL_READ_VERBS = ("show", "is-enabled")


def systemctl_user(*args: str) -> str | None:
    """Stdout of ``systemctl --user <args>`` on this machine, for ``hpc doctor``'s timer checks.

    The exit status is not a failure here (``is-enabled`` exits 1 for a disabled unit and still
    prints its state). ``None`` means there is nobody to ask: no ``systemctl``, no user manager on
    this login (stdout is then empty), or no answer within ``LOCAL_TIMEOUT_S``. Never raises for
    those; a verb that is not read-only is refused.
    """
    if not args or args[0] not in _SYSTEMCTL_READ_VERBS:
        raise ValueError(f"systemctl verb not allowed here: {args[:1]}")
    try:
        done = subprocess.run(
            ["systemctl", "--user", *args],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=LOCAL_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return _decode(done.stdout) if done.stdout.strip() else None


# --------------------------------------------------------------------------- connection multiplexing
def set_multiplex(aliases: Iterable[str]) -> None:
    """Declare which aliases opted in with ``ssh_multiplex: true``; replaces the previous set."""
    global _multiplex
    _multiplex = frozenset(alias for alias in aliases if alias)


def _control_dir() -> str | None:
    """A directory only this user can enter, for the master sockets: ``$XDG_RUNTIME_DIR/hpc-compute``
    (created 0700), else ``~/.ssh``. ``None`` when it is not private or the socket path would not fit."""
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime and os.path.isdir(runtime):
        path = os.path.join(runtime, "hpc-compute")
    else:
        path = os.path.expanduser("~/.ssh")
    os.makedirs(path, mode=0o700, exist_ok=True)
    info = os.stat(path)
    private = stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not stat.S_IMODE(info.st_mode) & 0o077
    fits = len(os.fsencode(path)) + 1 + _CONTROL_EXPANDED_LEN <= SOCKET_PATH_MAX
    return path if private and fits else None


@lru_cache(maxsize=None)
def multiplex_options(alias: str) -> tuple[str, ...]:
    """The ssh options that share one connection to ``alias`` between probes, or ``()`` for none.

    Empty when the user's own ssh configuration already sets a ``ControlPath`` for the host: that
    master is theirs (for example one opened by hand with a one-time password), and a second path
    here would go around it. Also empty when ``ssh -G`` cannot be read or no private directory is available. Cached, so
    ``ssh -G`` runs once per alias and process, not once per probe. Never raises.
    """
    try:
        options = _host_config(alias)
        if options is None or _own_control_path(options) is not None:
            return ()
        directory = _control_dir()
        if directory is None:
            return ()
        # ssh splits an option's value at spaces unless it is in double quotes, takes a backslash in
        # quotes as an escape, and expands %-tokens: the directory is quoted and escaped so that a
        # path such as "/Users/Ada Lovelace/.ssh" stays one path, and only CONTROL_NAME's %C is a token.
        escaped = directory.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
        control = f'"{os.path.join(escaped, CONTROL_NAME)}"'
        return ("-o", "ControlMaster=auto", "-o", f"ControlPath={control}", "-o", f"ControlPersist={CONTROL_PERSIST_S}")
    except Exception:  # noqa: BLE001 — a probe without a shared connection is still a probe
        return ()
