"""Ctrl-C while a command waits on ssh: every probing path hands the ssh calls an event, sets it on the
interrupt so they stop at once, and exits 130. The ssh call here is a fake that interrupts the main
thread itself and then waits for its event; no process is started."""

import json
import signal
import threading
import time
from pathlib import Path

import pytest

from compute import cli, config
from compute.probes import ssh

SKILL = Path(__file__).parent / "fixtures" / "skill"


@pytest.fixture
def interrupted_ssh(monkeypatch):
    """``ssh.run`` that sends SIGINT to the main thread, then reports whether its cancel event was set
    within five seconds (the time a real ssh call would otherwise go on running). The signal waits a
    moment, so that it arrives while the main thread waits for this call, as a person's Ctrl-C would."""
    stopped: list[bool] = []

    def run(alias, command, *, timeout=25.0, cancel_event=None):
        time.sleep(0.2)
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        stopped.append(cancel_event is not None and cancel_event.wait(5))
        return ssh.ProbeResult(rc=ssh.RC_CANCELLED, cancelled=True)

    monkeypatch.setattr(ssh, "run", run)
    return stopped


@pytest.fixture
def registry(tmp_path, monkeypatch):
    directory = tmp_path / "clusters"
    directory.mkdir()
    (directory / "c1.yaml").write_text("name: c1\nscheduler: slurm\nbudget_probe: myquota\n")
    monkeypatch.setenv(config.CONFIG_ENV, str(directory))
    return directory


@pytest.mark.parametrize(
    "argv",
    [
        ["--color", "never"],
        ["html", "-o", "PAGE"],
        ["doctor", "--probe"],
        ["add", "newbox"],
        ["add", "c2", "--from-skill", str(SKILL / "borealis.yaml"), "--ssh", "borealis"],
    ],
    ids=["overview", "html", "doctor-probe", "add", "add-from-skill"],
)
def test_ctrl_c_stops_the_running_ssh_call_and_exits_130(registry, interrupted_ssh, tmp_path, argv):
    argv = [str(tmp_path / "page.html") if token == "PAGE" else token for token in argv]
    assert cli.main(argv) == 130
    assert interrupted_ssh == [True]


def test_doctor_probe_does_not_probe_a_server_out_of_service(registry, capsys):
    (registry / "c1.yaml").write_text("name: c1\nscheduler: slurm\nbudget_probe: myquota\nstatus: disabled\n")
    assert cli.main(["doctor", "--probe", "--json"]) == 0  # the suite's network guard fails any ssh call
    assert json.loads(capsys.readouterr().out)["probe"] == [
        {"server": "c1", "grade": "not probed", "detail": "out of service"}
    ]
    assert cli.main(["doctor", "--probe", "--color", "never"]) == 0
    assert "c1           not probed   out of service" in capsys.readouterr().out
