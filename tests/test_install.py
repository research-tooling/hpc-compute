"""``install.sh``, run against stand-ins for ssh, rsync, uv and systemctl (``tests/install_checks.sh``).

Nothing is installed and no host is contacted: the stand-in ``ssh`` runs the remote command in a
scratch directory, once for each login shell the target of ``--to`` may have.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

CHECKS = Path(__file__).parent / "install_checks.sh"


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("rsync") is None, reason="needs bash and rsync")
def test_install_sh_installs_links_and_pushes_into_scratch_directories_only(tmp_path):
    result = subprocess.run(
        ["bash", str(CHECKS)],
        env={"PATH": "/usr/local/bin:/usr/bin:/bin", "TMPDIR": str(tmp_path), "HOME": str(tmp_path / "home")},
        capture_output=True,
        text=True,
        check=False,
    )
    report = result.stdout + result.stderr
    assert result.returncode == 0, report[-4000:]
    assert "FAIL" not in report and report.count("\nok ") > 20
