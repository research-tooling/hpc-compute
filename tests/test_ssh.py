"""Bounded local-process tests for probe cancellation and timeout cleanup."""

import os
import shutil
import signal
import subprocess
import threading
import time
from datetime import datetime

import pytest

from compute import config
from compute.probes import batch, budget, slurm, ssh

NONCE = "0123456789abcdef"
REAL_RUN = ssh.run
REAL_POPEN = subprocess.Popen
REAL_LOCAL_AUTH = ssh.local_auth  # the suite replaces it with "unknown" (conftest.no_local_auth)
REAL_LOCAL_AUTH_SINCE = ssh.local_auth_since  # ... and with "nothing valid"
REAL_LOCAL_AUTH_EXPIRES = ssh.local_auth_expires  # and these two with "nothing there" (conftest.no_local_services)
REAL_SYSTEMCTL_USER = ssh.systemctl_user

#: `ssh -G <alias>` for a certificate site and for a site behind a hand-opened master, cut down to the
#: lines that matter plus a few neighbors. The shape is the real one; every name is a placeholder.
SSH_G_CERT = """\
host certsite
user user1
hostname login.example.org
port 22
controlmaster false
identitiesonly yes
identityfile ~/.ssh/certsite
certificatefile {cert}
controlpersist no
"""
SSH_G_MASTER = """\
host otpsite
user user1
hostname login.example.org
port 22
controlmaster auto
identitiesonly yes
controlpath {socket}
identityfile ~/.ssh/otpsite
controlpersist yes
"""
#: `ssh-keygen -L -f <certificate>`; the timestamps are local time without a zone.
KEYGEN_L = """\
/home/user1/.ssh/id_login.example.org-cert.pub:
        Type: ssh-ed25519-cert-v01@openssh.com user certificate
        Public key: ED25519-CERT SHA256:PLACEHOLDERPLACEHOLDERPLACEHOLDERPLACEHOLDER000
        Signing CA: ED25519 SHA256:PLACEHOLDERPLACEHOLDERPLACEHOLDERPLACEHOLDER111 (using ssh-ed25519)
        Key ID: "placeholder-key-id"
        Serial: 0
        Valid: {valid}
        Principals:
                user1
        Critical Options: (none)
        Extensions:
                permit-agent-forwarding
                permit-port-forwarding
                permit-pty
"""
NOON = datetime(2026, 10, 12, 12, 0, 0)


def test_a_pre_cancelled_probe_does_not_spawn(monkeypatch):
    event = threading.Event()
    event.set()
    monkeypatch.setattr(ssh.subprocess, "Popen", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("spawned")))
    result = REAL_RUN(None, "printf nope", cancel_event=event)
    assert result.cancelled and result.rc == ssh.RC_CANCELLED and result.elapsed_s == 0


def test_a_probe_never_reads_the_callers_stdin():
    """ssh forwards its stdin to the remote command. Left attached, a probe would swallow the rest of
    the list in ``while read s; do hpc "$s"; done < list``, or keys typed at ``hpc watch``."""
    read_end, write_end = os.pipe()
    os.write(write_end, b"the caller's input\n")
    os.close(write_end)
    saved = os.dup(0)
    try:
        os.dup2(read_end, 0)  # the process's real stdin: a child inherits the descriptor, not sys.stdin
        result = REAL_RUN(None, "cat", timeout=5)  # `cat` reads its stdin to the end, as ssh does
        assert result.ok and result.stdout == ""
        assert os.read(0, 100) == b"the caller's input\n"
    finally:
        os.dup2(saved, 0)
        os.close(saved)
        os.close(read_end)


def test_a_process_start_failure_is_distinct_from_a_real_exit_127(monkeypatch):
    monkeypatch.setattr(ssh.subprocess, "Popen", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("missing")))
    result = REAL_RUN(None, "anything")
    assert result.rc == ssh.RC_NO_EXEC and result.no_exec


def test_remote_argv_disables_forwarding_and_ends_options_before_the_alias(monkeypatch):
    seen = []

    def refuse(argv, **kwargs):
        seen.append(argv)
        raise OSError("not spawned")

    monkeypatch.setattr(ssh.subprocess, "Popen", refuse)
    REAL_RUN("-oProxyCommand=touch pwned", "squeue")
    (argv,) = seen
    assert argv[0] == "ssh" and argv[-3:] == ["--", "-oProxyCommand=touch pwned", ssh.REMOTE_COMMAND]
    options = [value for flag, value in zip(argv[1:-4], argv[2:-3], strict=True) if flag == "-o"]
    assert "ForwardAgent=no" in options and "ClearAllForwardings=yes" in options and "BatchMode=yes" in options


def test_the_users_interactive_ssh_settings_cannot_change_a_probe(tmp_path):
    """``ssh -G`` prints the settings a connection would use, without connecting: with the probe's
    options, a ``RemoteCommand``, a forced terminal and a ``LocalCommand`` from the user's config are off."""
    if shutil.which("ssh") is None:
        pytest.skip("no ssh on this machine")
    config = tmp_path / "config"
    config.write_text(
        "Host box\n  HostName box.example.org\n  RemoteCommand tmux new -A -s main\n  RequestTTY force\n"
        "  PermitLocalCommand yes\n  LocalCommand touch /nonexistent/hpc-probe-ran-this\n  ForwardAgent yes\n"
    )
    argv = [ssh.SSH_BASE[0], "-G", "-F", str(config), *ssh.SSH_BASE[1:], "--", "box"]
    done = subprocess.run(argv, capture_output=True, stdin=subprocess.DEVNULL, timeout=10, check=True)
    options = ssh.parse_config(done.stdout.decode())
    assert "remotecommand" not in options
    assert options["requesttty"] == ["false"] and options["permitlocalcommand"] == ["no"]
    assert options["forwardagent"] == ["no"] and options["batchmode"] == ["yes"]


def _spawned_argv(monkeypatch, tmp_path, ssh_g, opted_in=("box",), path_max=4096):
    """The argv `ssh.run("box", ...)` would spawn, with `ssh -G` canned and the runtime dir under tmp_path
    (pytest's tmp_path alone is close to the real socket path limit, hence the raised default)."""
    seen, asked = [], []

    def refuse(argv, **kwargs):
        seen.append(argv)
        raise OSError("not spawned")

    monkeypatch.setattr(ssh.subprocess, "Popen", refuse)
    monkeypatch.setattr(ssh, "_local", lambda argv: asked.append(argv) or ssh_g)
    monkeypatch.setattr(ssh, "_multiplex", frozenset(opted_in))
    monkeypatch.setattr(ssh, "SOCKET_PATH_MAX", path_max)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    ssh.multiplex_options.cache_clear()
    try:
        REAL_RUN("box", "nvidia-smi")
        REAL_RUN("box", "nvidia-smi")
    finally:
        ssh.multiplex_options.cache_clear()
    assert seen[0] == seen[1] and seen[0][-3:] == ["--", "box", ssh.REMOTE_COMMAND]
    return seen[0], asked


def test_an_opted_in_alias_shares_one_connection_through_a_private_socket(monkeypatch, tmp_path):
    argv, asked = _spawned_argv(monkeypatch, tmp_path, "user user1\nhostname box.example.org\n")
    control = tmp_path / "hpc-compute" / "hpc-cm-%C"
    assert argv[-9:-3] == ["-o", "ControlMaster=auto", "-o", f'ControlPath="{control}"', "-o", "ControlPersist=120"]
    assert control.parent.stat().st_mode & 0o777 == 0o700
    assert asked == [["ssh", "-G", "--", "box"]]  # read once for two probes
    assert argv[:-9] == ssh.SSH_BASE
    # the socket is "hpc-cm-" + 40 hex + ssh's 17-character temporary suffix; one byte over is not used
    fits = len(str(control.parent)) + 1 + 7 + 40 + 17
    assert len(_spawned_argv(monkeypatch, tmp_path, "user user1\n", path_max=fits)[0]) == len(argv)
    assert _spawned_argv(monkeypatch, tmp_path, "user user1\n", path_max=fits - 1)[0] == [*ssh.SSH_BASE, *argv[-3:]]


def test_a_socket_directory_with_a_space_quote_or_percent_sign_reaches_ssh_as_one_path(monkeypatch, tmp_path):
    if shutil.which("ssh") is None:
        pytest.skip("no ssh on this machine")
    runtime = tmp_path / 'my "runtime" 100%\\dir'
    runtime.mkdir()
    argv, _asked = _spawned_argv(monkeypatch, runtime, "user user1\n")
    monkeypatch.setattr(subprocess, "Popen", REAL_POPEN)  # _spawned_argv refused every process
    config = tmp_path / "config"
    config.write_text("Host box\n  HostName box.example.org\n")
    done = subprocess.run(
        ["ssh", "-G", "-F", str(config), *argv[-9:-3], "--", "box"],
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=10,
        check=True,
    )
    (path,) = ssh.parse_config(done.stdout.decode())["controlpath"]
    prefix = f"{runtime / 'hpc-compute'}/hpc-cm-"
    assert path.startswith(prefix) and len(path) == len(prefix) + 40  # %C: 40 hex characters


def test_an_alias_that_did_not_opt_in_gets_no_control_options_and_no_ssh_g(monkeypatch, tmp_path):
    argv, asked = _spawned_argv(monkeypatch, tmp_path, "user user1\n", opted_in=("other",))
    assert argv == [*ssh.SSH_BASE, "--", "box", ssh.REMOTE_COMMAND] and asked == []
    assert not (tmp_path / "hpc-compute").exists()


def test_a_host_with_its_own_control_path_is_left_to_that_master(monkeypatch, tmp_path):
    argv, _asked = _spawned_argv(monkeypatch, tmp_path, SSH_G_MASTER.format(socket=tmp_path / "cm-own"))
    assert argv == [*ssh.SSH_BASE, "--", "box", ssh.REMOTE_COMMAND]
    argv, _asked = _spawned_argv(monkeypatch, tmp_path, None)  # `ssh -G` failed: not known, so not shared
    assert argv == [*ssh.SSH_BASE, "--", "box", ssh.REMOTE_COMMAND]
    (tmp_path / "hpc-compute").mkdir(exist_ok=True)
    (tmp_path / "hpc-compute").chmod(0o755)  # a socket directory others can enter is not used
    argv, _asked = _spawned_argv(monkeypatch, tmp_path, "user user1\n")
    assert argv == [*ssh.SSH_BASE, "--", "box", ssh.REMOTE_COMMAND]


def test_cancellation_terminates_the_owned_process_group_promptly():
    event = threading.Event()
    timer = threading.Timer(0.05, event.set)
    timer.start()
    started = time.monotonic()
    try:
        result = REAL_RUN(None, "sleep 10", timeout=5, cancel_event=event)
    finally:
        timer.cancel()
    assert time.monotonic() - started < 1.5
    assert result.cancelled and result.error_line == "cancelled"


def test_an_interrupt_while_waiting_stops_the_owned_process_group_and_is_raised_again(monkeypatch):
    started = []
    real_pump = ssh._pump

    def interrupted_once(proc, *args, **kwargs):
        """The first wait for output raises ``KeyboardInterrupt``, as Ctrl-C in the wait loop does."""
        if not started:
            started.append(proc)
            raise KeyboardInterrupt
        return real_pump(proc, *args, **kwargs)

    monkeypatch.setattr(ssh, "_pump", interrupted_once)
    with pytest.raises(KeyboardInterrupt):
        REAL_RUN(None, "sleep 30; true", timeout=60)  # `; true` keeps bash as the leader, sleep as its child
    (proc,) = started
    try:
        assert proc.wait(timeout=10) == -signal.SIGTERM
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)


def test_timeout_terminates_the_owned_process_group_promptly():
    started = time.monotonic()
    result = REAL_RUN(None, "sleep 10", timeout=0.05)
    assert time.monotonic() - started < 1.5
    assert result.timed_out and result.error_line.startswith("timed out after")


def test_process_group_exit_between_identity_check_and_term_never_raises(monkeypatch):
    """The group is stopped (from outside) after the existence check and before the TERM, which
    then finds no process. The command outlives the 0.1 s minimum deadline fifty times over."""
    real_killpg = ssh.os.killpg
    calls = 0

    def raced(group, sig):
        nonlocal calls
        calls += 1
        if calls == 2:
            real_killpg(group, signal.SIGTERM)
            raise ProcessLookupError
        return real_killpg(group, sig)

    monkeypatch.setattr(ssh.os, "killpg", raced)
    result = REAL_RUN(None, "sleep 5", timeout=0.01)
    assert result.timed_out and calls == 2


def test_exited_leader_with_open_descendant_pipe_is_stopped_with_its_owned_group():
    """A stop at the 0.05 s deadline returns in about 0.1 s; waiting for the descendant would take 10 s."""
    started = time.monotonic()
    result = REAL_RUN(None, "(sleep 10) & exit 0", timeout=0.05)
    assert time.monotonic() - started < 2.0
    assert result.timed_out and "survived TERM" not in result.error_line


def test_output_past_the_limit_stops_the_process_and_is_not_held(monkeypatch):
    """``yes`` prints without end. The result comes back long before the timeout, as an error whose
    first line says why, and holds no more than the limit per stream."""
    monkeypatch.setattr(ssh, "MAX_OUTPUT_BYTES", 256 * 1024)
    started = time.monotonic()
    result = REAL_RUN(None, "yes 'job name'", timeout=20)
    assert time.monotonic() - started < 5
    assert result.output_exceeded and not result.ok and not result.timed_out
    assert result.rc == ssh.RC_OUTPUT_LIMIT
    assert result.error_line.startswith("output exceeded the ")
    assert len(result.stdout) <= 256 * 1024


def test_output_at_the_limit_is_still_read_whole(monkeypatch):
    monkeypatch.setattr(ssh, "MAX_OUTPUT_BYTES", 64 * 1024)
    result = REAL_RUN(None, "head -c 65536 /dev/zero | tr '\\0' x; echo err >&2", timeout=10)
    assert result.ok and len(result.stdout) == 64 * 1024 and result.stderr == "err\n"


def test_remote_text_reaches_the_program_without_escape_sequences_or_control_characters():
    raw = (
        "job\x1b[31;1mred\x1b[0m\r\n"  # color, and a Windows line end
        "over\rwrite\x08\x00\n"  # carriage return, backspace, NUL
        "\x1b]0;title\x07\x1b]8;;https://example.org\x1b\\link\x1b]8;;\x1b\\\n"  # window title, hyperlink
        "\x1b[2J\x1b[H\x1b(B\x1bc\u009b31mc1\u009dosc\u009c\x7f\n"  # clear screen, home, charset, reset, C1 forms
        "\x1b]0;never ends\n@@COMPUTE:BUDGET@@\n"  # an unterminated title stops at its line end
        "tab\tü │ ok\n"  # a tab becomes a space
        "name‮txt.exe⁦x⁩\n"  # a right-to-left override and an isolate
    ).encode()
    expected = "jobred\noverwrite\nlink\nc1\n\n@@COMPUTE:BUDGET@@\ntab ü │ ok\nnametxt.exex\n"
    assert ssh._decode(raw) == expected
    assert ssh._decode(None) == "" and ssh._decode(b"\xff") == "�"


def test_remote_text_keeps_no_character_a_cluster_file_value_may_not_hold():
    """The decoder and ``config.has_control`` agree: what a value of a cluster file may not contain,
    text from a server does not keep, apart from the line end."""
    acted_on = [chr(point) for point in range(0x2100) if config.has_control(chr(point)) and chr(point) != "\n"]
    assert acted_on and all(ssh._decode(ch.encode()) in ("", " ") for ch in acted_on)
    assert {ch for ch in map(chr, range(0x2100)) if ch in ssh.BIDI_CONTROLS} <= set(acted_on)


def test_a_probe_result_carries_no_terminal_control_from_either_stream():
    result = REAL_RUN(None, r"printf 'job\033[31m1\033[0m\r\n'; printf 'err\033]0;t\007\r\n' >&2", timeout=5)
    assert (result.stdout, result.stderr) == ("job1\n", "err\n")


def test_a_coloring_quota_tool_reads_as_plain_text_after_decoding(probe_text):
    """Meluxina's ``myquota`` colors its output with no terminal; the recording keeps the escapes."""
    decoded = ssh._decode(probe_text("budget/meluxina_cmd.txt").encode())
    assert "\x1b" not in decoded
    assert budget.parse_raw_line(decoded) == "/project/home/p1 40 500 8% 83742 1000000 8%"


def test_real_batch_framing_handles_unterminated_output_and_failure():
    result = REAL_RUN(None, batch.combine([("first", "printf payload"), ("second", "false")], NONCE))
    sections = batch.split_results(result.stdout, NONCE)
    assert sections["first"].text == "payload" and sections["first"].rc == 0
    assert sections["second"].text == "" and sections["second"].rc == 1


def _recorded_popen(monkeypatch):
    """Let the real Popen run, remembering each argv."""
    seen = []

    def spy(argv, **kwargs):
        seen.append(list(argv))
        return REAL_POPEN(argv, **kwargs)

    monkeypatch.setattr(ssh.subprocess, "Popen", spy)
    return seen


def test_the_script_travels_on_stdin_and_the_nonce_is_in_no_argv(monkeypatch):
    seen = _recorded_popen(monkeypatch)
    nonce = batch.new_nonce()
    result = REAL_RUN(None, batch.combine([("first", "printf payload")], nonce))
    assert batch.split_results(result.stdout, nonce)["first"].text == "payload"
    (argv,) = seen
    assert argv == ssh.LOCAL_ARGV and not any(nonce in arg for arg in argv)


def test_the_ssh_argv_carries_the_fixed_command_and_never_the_script(monkeypatch):
    seen = []

    def refuse(argv, **kwargs):
        seen.append((argv, kwargs))
        raise OSError("not spawned")

    monkeypatch.setattr(ssh.subprocess, "Popen", refuse)
    nonce = batch.new_nonce()
    REAL_RUN("box", batch.combine([("queue", slurm.queue_command(nonce))], nonce))
    ((argv, kwargs),) = seen
    assert argv[-3:] == ["--", "box", ssh.REMOTE_COMMAND]
    assert not any(nonce in arg for arg in argv) and kwargs["stdin"] == subprocess.PIPE


def test_a_script_larger_than_the_pipe_buffer_is_delivered_while_output_is_read():
    """Written from the pump's own loop: no deadlock however large the script or the reply, and the
    4 MiB output cap still applies."""
    script = "x=1\n" * 400_000 + "seq 1 200000\n"  # ~1.6 MB of script, ~1.3 MB of output
    result = REAL_RUN(None, script, timeout=20)
    assert result.ok and result.stdout.splitlines()[-1] == "200000"
    over = REAL_RUN(None, "head -c 6000000 /dev/zero | tr '\\0' a", timeout=20)
    assert over.output_exceeded


def test_a_command_that_reads_stdin_cannot_swallow_the_rest_of_the_script():
    result = REAL_RUN(None, "( cat ); echo after")
    assert result.ok and result.stdout == "after\n"


def test_a_process_that_never_reads_its_stdin_does_not_hang_the_probe(monkeypatch):
    monkeypatch.setattr(ssh, "LOCAL_ARGV", ["bash", "-c", "echo done"])
    result = REAL_RUN(None, "z" * 2_000_000, timeout=10)
    assert result.ok and result.stdout == "done\n"


# --------------------------------------------------------------------------- local auth precheck
def test_ssh_g_output_parses_to_lower_case_keywords_with_repeats_kept():
    text = SSH_G_CERT.format(cert="~/.ssh/a-cert.pub") + "certificatefile ~/.ssh/b-cert.pub\nIdentityAgent none\n\n"
    options = ssh.parse_config(text)
    assert options["certificatefile"] == ["~/.ssh/a-cert.pub", "~/.ssh/b-cert.pub"]
    assert options["hostname"] == ["login.example.org"] and options["identityagent"] == ["none"]
    assert "controlpath" not in options
    socket = "/home/user1/.ssh/cm-user1@login.example.org-22"
    assert ssh.parse_config(SSH_G_MASTER.format(socket=socket))["controlpath"] == [socket]


@pytest.mark.parametrize(
    ("valid", "state"),
    [
        ("from 2026-10-12T08:11:14 to 2026-10-12T18:12:14", "valid"),
        ("from 2026-10-07T09:31:18 to 2026-10-07T19:32:18", "lapsed"),
        ("from 2026-10-12T02:00:00 to 2026-10-12T12:00:00", "lapsed"),  # the end is not part of the span
        ("from 2026-10-12T12:00:01 to 2026-10-12T22:00:01", "unknown"),  # not valid yet: renewing would not help
        ("forever", "valid"),
        ("before 2026-10-12T18:12:14", "valid"),
        ("before 2026-10-12T08:00:00", "lapsed"),
        ("after 2026-10-12T08:00:00", "valid"),
        ("from yesterday to tomorrow", "unknown"),
        ("from 2026-13-45T99:99:99 to 2026-10-12T18:12:14", "unknown"),
    ],
)
def test_the_valid_line_of_a_certificate_listing_is_read_against_local_time(valid, state):
    assert ssh.cert_validity(KEYGEN_L.format(valid=valid), NOON) == state


def test_a_certificate_listing_without_a_readable_valid_line_is_unknown():
    assert ssh.cert_validity("", NOON) == "unknown"
    assert ssh.cert_validity("id-cert.pub is not a certificate\n", NOON) == "unknown"
    assert ssh.cert_validity(KEYGEN_L.format(valid="forever").replace("Valid:", "Validity:"), NOON) == "unknown"


def _local_tools(monkeypatch, ssh_g, valid="forever"):
    """Serve canned `ssh -G` and `ssh-keygen -L` output; returns the argv of every local command run."""
    seen: list[list[str]] = []

    def local(argv):
        seen.append(argv)
        if argv[0] == "ssh":
            return ssh_g
        return None if valid is None else KEYGEN_L.format(valid=valid)

    monkeypatch.setattr(ssh, "_local", local)
    return seen


def test_a_master_socket_decides_by_existing_and_the_master_is_never_asked(monkeypatch, tmp_path):
    socket = tmp_path / "cm-user1@login.example.org-22"
    seen = _local_tools(monkeypatch, SSH_G_MASTER.format(socket=socket))
    assert REAL_LOCAL_AUTH("otpsite") == "lapsed"
    socket.touch()
    assert REAL_LOCAL_AUTH("otpsite") == "valid"
    assert seen == [["ssh", "-G", "--", "otpsite"]] * 2  # no `ssh -O check`, no ssh-keygen: nothing can connect


def test_a_certificate_decides_by_its_validity_and_what_cannot_be_read_is_unknown(monkeypatch, tmp_path):
    cert = tmp_path / "id_login.example.org-cert.pub"
    config = SSH_G_CERT.format(cert=cert) + "controlpath none\n"  # "none" is ssh's word for no master
    span = "from 2026-10-12T08:11:14 to 2026-10-12T18:12:14"

    seen = _local_tools(monkeypatch, config, span)
    assert REAL_LOCAL_AUTH("certsite", now=NOON) == "unknown" and len(seen) == 1  # no such file: ssh-keygen not run
    cert.touch()
    assert REAL_LOCAL_AUTH("certsite", now=NOON) == "valid"
    assert seen[-1] == ["ssh-keygen", "-L", "-f", str(cert)]
    assert REAL_LOCAL_AUTH("certsite", now=datetime(2026, 10, 12, 18, 12, 14)) == "lapsed"

    _local_tools(monkeypatch, config, "garbage")
    assert REAL_LOCAL_AUTH("certsite", now=NOON) == "unknown"
    _local_tools(monkeypatch, config, None)  # ssh-keygen failed
    assert REAL_LOCAL_AUTH("certsite", now=NOON) == "unknown"
    _local_tools(monkeypatch, "user user1\nhostname login.example.org\n")  # a plain key: nothing to judge by
    assert REAL_LOCAL_AUTH("certsite", now=NOON) == "unknown"
    monkeypatch.setattr(ssh, "_local", lambda argv: (_ for _ in ()).throw(OSError("no ssh here")))
    assert REAL_LOCAL_AUTH("certsite", now=NOON) == "unknown"  # never raises


def test_the_expiry_of_a_valid_certificate_is_reported_and_nothing_else_has_one(monkeypatch, tmp_path):
    cert = tmp_path / "id_login.example.org-cert.pub"
    cert.touch()
    config = SSH_G_CERT.format(cert=cert)
    _local_tools(monkeypatch, config, "from 2026-10-12T08:11:14 to 2026-10-12T18:12:14")
    assert REAL_LOCAL_AUTH_EXPIRES("certsite", now=NOON) == datetime(2026, 10, 12, 18, 12, 14)
    assert REAL_LOCAL_AUTH_EXPIRES("certsite", now=datetime(2026, 10, 13)) is None  # lapsed: nothing remains
    _local_tools(monkeypatch, config, "forever")
    assert REAL_LOCAL_AUTH_EXPIRES("certsite", now=NOON) is None
    _local_tools(monkeypatch, SSH_G_MASTER.format(socket=tmp_path / "cm"))
    assert REAL_LOCAL_AUTH_EXPIRES("otpsite", now=NOON) is None  # a master socket carries no date
    monkeypatch.setattr(ssh, "_local", lambda argv: (_ for _ in ()).throw(OSError("no ssh here")))
    assert REAL_LOCAL_AUTH_EXPIRES("certsite", now=NOON) is None


def test_a_valid_login_dates_from_when_its_socket_or_certificate_was_written(monkeypatch, tmp_path):
    cert = tmp_path / "id_login.example.org-cert.pub"
    config = SSH_G_CERT.format(cert=cert)
    _local_tools(monkeypatch, config, "from 2026-10-12T08:11:14 to 2026-10-12T18:12:14")
    assert REAL_LOCAL_AUTH_SINCE("certsite", now=NOON) is None  # no such file
    cert.touch()
    os.utime(cert, (1_760_000_000, 1_760_000_000))
    assert REAL_LOCAL_AUTH_SINCE("certsite", now=NOON) == 1_760_000_000
    assert REAL_LOCAL_AUTH_SINCE("certsite", now=datetime(2026, 10, 13)) is None  # lapsed: not a login

    socket = tmp_path / "cm-user1@login.example.org-22"
    _local_tools(monkeypatch, SSH_G_MASTER.format(socket=socket))
    assert REAL_LOCAL_AUTH_SINCE("otpsite") is None
    socket.touch()
    os.utime(socket, (1_760_000_500, 1_760_000_500))
    assert REAL_LOCAL_AUTH_SINCE("otpsite") == 1_760_000_500
    monkeypatch.setattr(ssh, "_local", lambda argv: (_ for _ in ()).throw(OSError("no ssh here")))
    assert REAL_LOCAL_AUTH_SINCE("otpsite") is None  # never raises


def test_systemctl_is_asked_read_only_and_a_machine_without_it_answers_none(monkeypatch):
    seen: list[list[str]] = []

    def fake(stdout, rc=0, error=None):
        def run(argv, **kwargs):
            seen.append(argv)
            if error is not None:
                raise error
            return ssh.subprocess.CompletedProcess(argv, rc, stdout=stdout, stderr=b"")

        monkeypatch.setattr(ssh.subprocess, "run", run)

    fake(b"disabled\n", rc=1)  # the exit status is the answer's, not a failure
    assert REAL_SYSTEMCTL_USER("is-enabled", "compute-snapshot.timer") == "disabled\n"
    assert seen == [["systemctl", "--user", "is-enabled", "compute-snapshot.timer"]]
    fake(b"", rc=1)  # "Failed to connect to bus": no user manager on this login
    assert REAL_SYSTEMCTL_USER("show", "compute-snapshot.service") is None
    fake(b"", error=FileNotFoundError("systemctl"))
    assert REAL_SYSTEMCTL_USER("show", "compute-snapshot.service") is None
    fake(b"", error=ssh.subprocess.TimeoutExpired("systemctl", 3))
    assert REAL_SYSTEMCTL_USER("show", "compute-snapshot.service") is None
    seen.clear()
    for verb in ("enable", "disable", "start", "daemon-reload"):
        with pytest.raises(ValueError):
            REAL_SYSTEMCTL_USER(verb, "compute-snapshot.timer")
    assert seen == []
