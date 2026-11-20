"""``hpc doctor``'s checks of this machine: the snapshot timer, the cache's age, the login state and
the cluster files of the job-submission skill. Every local tool is faked (``conftest.no_local_services`` makes "nothing
installed" the default), so the findings here never depend on the machine the suite runs on."""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from compute import cache, doctor, skillimport
from compute.model import FleetSnapshot, SectionStatus, ServerSnapshot
from compute.probes import ssh

TODAY = date(2026, 10, 12)
NOW = datetime(2026, 10, 12, 10, 0, tzinfo=timezone.utc)
SKILL = Path(__file__).parent / "fixtures" / "skill"
CLUSTER = "name: {name}\nscheduler: slurm\nfs_root: /p\n"


def _systemctl(monkeypatch, enabled: set[str], result: str = "success", status: int = 0):
    """A user manager with ``enabled`` timers and one last run of the snapshot service."""

    def answer(*args):
        if args[0] == "is-enabled":
            return "enabled\n" if args[1] in enabled else "not-found\n"
        return f"Result={result}\nExecMainExitTimestamp=Sat 2001-02-03 04:05:06 UTC\nExecMainStatus={status}\n"

    monkeypatch.setattr(ssh, "systemctl_user", answer)


def _codes(report: doctor.DoctorReport, level: str | None = None) -> list[str]:
    return [f.code for f in report.findings if level is None or f.level == level]


def _registry(tmp_path: Path, text: str = CLUSTER.format(name="one")) -> Path:
    directory = tmp_path / "clusters"
    directory.mkdir()
    (directory / "one.yaml").write_text(text)
    return directory


def test_a_machine_without_a_timer_and_a_healthy_timer_have_no_finding(tmp_path, monkeypatch):
    directory = _registry(tmp_path)
    assert _codes(doctor.check(directory, TODAY, NOW)) == []  # no systemctl, or no user manager
    _systemctl(monkeypatch, {doctor.SNAPSHOT_TIMER})
    report = doctor.check(directory, TODAY, NOW)
    assert _codes(report) == [] and report.exit_code == 0


def test_a_failing_snapshot_service_is_a_warning(tmp_path, monkeypatch):
    """A snapshot service whose last run failed, under an enabled timer, is a warning that carries the
    result, the exit status and the time as systemctl reports them."""
    directory = _registry(tmp_path)
    _systemctl(monkeypatch, {doctor.SNAPSHOT_TIMER}, result="exit-code", status=203)
    report = doctor.check(directory, TODAY, NOW)
    assert _codes(report, doctor.WARN) == ["TIMER_FAILING"] and report.exit_code == 2
    (failing,) = report.findings
    assert "Result=exit-code, exit status 203, Sat 2001-02-03 04:05:06 UTC" in failing.message
    # A failed last run of a service whose timer is not enabled is nobody's schedule.
    _systemctl(monkeypatch, set(), result="exit-code", status=203)
    assert _codes(doctor.check(directory, TODAY, NOW)) == []


def test_installed_units_that_differ_from_the_checkout_are_stale(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    (checkout / "contrib" / "systemd").mkdir(parents=True)
    link = tmp_path / "config" / "clusters"  # the registry is not in the checkout: the units are found from the package
    link.mkdir(parents=True)
    (link / "one.yaml").write_text(CLUSTER.format(name="one"))
    installed = tmp_path / "units"
    installed.mkdir()
    monkeypatch.setattr(doctor, "unit_dir", lambda: installed)
    monkeypatch.setattr(doctor, "shipped_unit_dir", lambda: checkout / "contrib" / "systemd")
    for unit in (doctor.SNAPSHOT_SERVICE, doctor.SNAPSHOT_TIMER):
        (checkout / "contrib" / "systemd" / unit).write_text("ExecStart=%h/.local/bin/hpc html\n")
    assert _codes(doctor.check(link, TODAY, NOW)) == []  # never installed here: nothing to be stale
    (installed / doctor.SNAPSHOT_TIMER).write_text("ExecStart=%h/.local/bin/hpc html\n")
    (installed / doctor.SNAPSHOT_SERVICE).write_text("ExecStart=%h/.local/bin/compute html\n")
    (finding,) = doctor.check(link, TODAY, NOW).findings
    assert (finding.code, finding.level) == ("TIMER_STALE", doctor.WARN)
    assert doctor.SNAPSHOT_SERVICE in finding.message and doctor.SNAPSHOT_TIMER not in finding.message
    (installed / doctor.SNAPSHOT_SERVICE).write_text("ExecStart=%h/.local/bin/hpc html\n")
    assert _codes(doctor.check(link, TODAY, NOW)) == []


def test_a_day_old_cache_is_noted_only_while_a_timer_is_enabled(tmp_path, monkeypatch):
    directory = _registry(tmp_path)

    def cached(age: timedelta) -> None:
        status = SectionStatus(last_attempt_at=NOW, last_success_at=NOW - age, error="unreachable")
        cache.write(FleetSnapshot(servers=[ServerSnapshot(name="one", section_status={"jobs": status})]))

    cached(timedelta(hours=30))
    assert _codes(doctor.check(directory, TODAY, NOW)) == []  # no timer: an old cache is just an old cache
    _systemctl(monkeypatch, {doctor.SNAPSHOT_TIMER})
    report = doctor.check(directory, TODAY, NOW)
    assert _codes(report, doctor.NOTE) == ["CACHE_OLD"] and "30 h old" in report.findings[0].message
    assert report.exit_code == 0
    cached(timedelta(hours=23))
    assert _codes(doctor.check(directory, TODAY, NOW)) == []


def test_a_lapsed_login_and_a_certificates_remaining_time_are_notes(tmp_path, monkeypatch):
    directory = _registry(tmp_path, CLUSTER.format(name="one") + 'auth_hint: "cert lapsed — renew it (web+2FA)"\n')
    (directory / "two.yaml").write_text(CLUSTER.format(name="two"))  # no auth_hint: its login is not judged
    asked: list[str] = []
    monkeypatch.setattr(ssh, "local_auth", lambda alias, **_kwargs: asked.append(alias) or ssh.AUTH_LAPSED)
    report = doctor.check(directory, TODAY, NOW)
    assert [(f.code, f.level, f.cluster) for f in report.findings] == [("AUTH_LAPSED", doctor.NOTE, "one")]
    assert "cert lapsed — renew it (web+2FA)" in report.findings[0].message and asked == ["one"]

    monkeypatch.setattr(ssh, "local_auth", lambda alias, **_kwargs: ssh.AUTH_VALID)
    assert _codes(doctor.check(directory, TODAY, NOW)) == []  # valid, and no expiry to report (a master socket)
    local_now = NOW.astimezone().replace(tzinfo=None)
    monkeypatch.setattr(ssh, "local_auth_expires", lambda alias, **_kwargs: local_now + timedelta(hours=3, minutes=5))
    (finding,) = doctor.check(directory, TODAY, NOW).findings
    assert finding.code == "AUTH_EXPIRES" and "valid for another 3 h 05 min" in finding.message


def test_a_cluster_that_differs_from_the_skills_cluster_file_gets_a_note_per_field(tmp_path, monkeypatch):
    monkeypatch.setattr(skillimport, "ssh_config_path", lambda: tmp_path / "no-ssh-config")
    monkeypatch.setenv(skillimport.SKILL_ENV, str(SKILL))
    mapped = skillimport.map_skill(skillimport.read_skill(SKILL / "borealis.yaml"))
    directory = tmp_path / "clusters"
    directory.mkdir()
    (directory / "borealis.yaml").write_text(skillimport.generate_yaml(mapped, today=TODAY))
    (directory / "one.yaml").write_text(CLUSTER.format(name="one"))  # no cluster file of the skill: not compared
    assert "SKILL_DRIFT" not in _codes(doctor.check(directory, TODAY, NOW))

    text = (directory / "borealis.yaml").read_text().replace(mapped.fs_root, "/somewhere/else")
    (directory / "borealis.yaml").write_text(text)
    report = doctor.check(directory, TODAY, NOW)
    drift = [f for f in report.findings if f.code == "SKILL_DRIFT"]
    assert [(f.level, f.cluster) for f in drift] == [(doctor.NOTE, "borealis")]
    assert drift[0].message.startswith(
        f"fs_root: the skill's cluster file says {mapped.fs_root}, this registry /somewhere/else"
    )
    # Without the skill directory there is nothing to compare with, and nothing is said.
    monkeypatch.setenv(skillimport.SKILL_ENV, str(tmp_path / "absent"))
    assert "SKILL_DRIFT" not in _codes(doctor.check(directory, TODAY, NOW))


def test_a_cluster_renamed_here_is_still_compared_with_its_launch_side_file_through_the_ssh_alias(tmp_path, monkeypatch):
    """The launch-side file is `borealis.yaml`; this registry calls the cluster `north-borealis` and keeps
    `ssh: borealis`. Looked up by name alone, the renamed cluster was never compared."""
    monkeypatch.setattr(skillimport, "ssh_config_path", lambda: tmp_path / "no-ssh-config")
    monkeypatch.setenv(skillimport.SKILL_ENV, str(SKILL))
    mapped = skillimport.map_skill(skillimport.read_skill(SKILL / "borealis.yaml"))
    assert mapped.ssh == "borealis"
    directory = tmp_path / "clusters"
    directory.mkdir()
    text = skillimport.generate_yaml(mapped, today=TODAY).replace("name: borealis", "name: north-borealis", 1)
    (directory / "north-borealis.yaml").write_text(text.replace(mapped.fs_root, "/somewhere/else"))
    drift = [f for f in doctor.check(directory, TODAY, NOW).findings if f.code == "SKILL_DRIFT"]
    assert [(f.cluster, f.message.split(":")[0]) for f in drift] == [("north-borealis", "fs_root")]
    assert str(SKILL / "borealis.yaml") in drift[0].message


def _pool_registry(tmp_path: Path, owner: str, drawer: str) -> Path:
    directory = tmp_path / "clusters"
    directory.mkdir(parents=True)
    (directory / "owner.yaml").write_text(CLUSTER.format(name="owner") + owner)
    (directory / "drawer.yaml").write_text(CLUSTER.format(name="drawer") + drawer)
    return directory


def test_a_pool_must_name_a_cluster_with_the_same_account_and_a_limit(tmp_path):
    owner = "allocations:\n  a:\n    account: acct1\n    limit: 2500\n    ends: 2027-05-31\n"
    good = "allocations:\n  a:\n    account: acct1\n    pool: owner\n"
    report = doctor.check(_pool_registry(tmp_path, owner, good), TODAY, NOW)
    assert _codes(report) == []  # the pool's owner carries `ends`, so the drawer gets no GRANT_NO_ENDS note

    missing = good.replace("owner", "nowhere")
    assert _codes(doctor.check(_pool_registry(tmp_path / "1", owner, missing), TODAY, NOW)) == ["POOL_NO_CLUSTER"]
    other_account = good.replace("acct1", "acct2")
    assert _codes(doctor.check(_pool_registry(tmp_path / "2", owner, other_account), TODAY, NOW)) == ["POOL_NO_ACCOUNT"]
    no_limit = owner.replace("    limit: 2500\n", "")
    assert _codes(doctor.check(_pool_registry(tmp_path / "3", no_limit, good), TODAY, NOW), doctor.HARD) == ["POOL_NO_LIMIT"]
    both = good + "    limit: 5\n"
    assert "POOL_AND_LIMIT" in _codes(doctor.check(_pool_registry(tmp_path / "4", owner, both), TODAY, NOW), doctor.HARD)
