"""How a whole ``hpc`` process ends when its surroundings go away: a reader that closes the pipe, a
Ctrl-C while the modules are still loading. Each test runs the command in a child Python with its
home, state and config directories inside the test's own temporary directory."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import compute

SRC = str(Path(compute.__file__).resolve().parents[1])


def _env(tmp_path: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("COMPUTE_SKILL_CLUSTERS", "CLAUDE_CONFIG_DIR", "XDG_RUNTIME_DIR")}
    (tmp_path / "home").mkdir(exist_ok=True)
    env.update(
        HOME=str(tmp_path / "home"),
        XDG_STATE_HOME=str(tmp_path / "state"),
        COMPUTE_CONFIG_DIR=str(tmp_path / "clusters"),
        PYTHONPATH=SRC,
    )
    return env


@pytest.mark.parametrize("argv", [["example"], ["doctor", "--json"]])
def test_a_reader_that_closes_the_pipe_ends_the_run_quietly_with_141(tmp_path, argv):
    read_end, write_end = os.pipe()
    os.close(read_end)  # the reader is gone before the first byte, as with `hpc doctor | head -0`
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "compute", *argv], stdout=write_end, stderr=subprocess.PIPE, env=_env(tmp_path), timeout=60
        )
    finally:
        os.close(write_end)
    assert (proc.returncode, proc.stderr.decode()) == (141, "")


def test_ctrl_c_while_the_modules_load_exits_130_without_a_traceback(tmp_path):
    interrupt_on_import = (
        "import sys\n"
        "class Interrupt:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'compute.gate':\n"
        "            raise KeyboardInterrupt\n"
        "sys.meta_path.insert(0, Interrupt())\n"
        "from compute.cli import main\n"
    )
    proc = subprocess.run([sys.executable, "-c", interrupt_on_import], capture_output=True, env=_env(tmp_path), timeout=60)
    assert (proc.returncode, proc.stderr.decode()) == (130, "")
