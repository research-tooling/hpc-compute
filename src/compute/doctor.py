"""Offline consistency check of the cluster registry and of this machine's setup — no network.

The checks look for failures that nothing else reports: a tilde ``fs_root`` on a SLURM cluster
(SLURM does not expand it, so every log lands in a literal ``~`` directory), two grants both marked
``current`` (the wrong account is accepted by SLURM and the job simply never starts), a grant that
has ended. Each check answers "what would go wrong later, and where".

The second half is about this machine, for things that fail without anyone being told: the snapshot
timer (a unit whose command fails runs on schedule and nothing reports it), a cache nobody
refreshes, a lapsed login, and the cluster file of the job-submission skill (``slurm-experiments``)
saying something else. Those ask the local ``systemctl``, ``ssh -G`` and ``ssh-keygen -L`` through
``probes.ssh``.

Severity has three levels:

* ``hard`` — the config cannot do what it claims; something will break or already has.
* ``warn`` — true and actionable now (a grant ends in 12 days).
* ``note`` — worth knowing, not wrong: a grant whose end date nobody has confirmed yet carries no
  ``ends``, and a guessed one would be worse.

Exit status: 0 when there is nothing or only notes, 2 when there is a hard finding or a warning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

from . import cache, config, skillimport
from .config import ClusterConfig, allocation_state, days_left, is_disabled, select_allocation, valid_account
from .model import Kind, epoch
from .probes import ssh

HARD = "hard"
WARN = "warn"
NOTE = "note"

_RANK = {HARD: 0, WARN: 1, NOTE: 2}

#: The units ``install.sh --timer`` installs.
SNAPSHOT_SERVICE = "compute-snapshot.service"
SNAPSHOT_TIMER = "compute-snapshot.timer"
#: With a timer enabled the cache is at most ~15 minutes old; past this something has stopped.
CACHE_OLD_AFTER_S = 24 * 3600


@dataclass(slots=True)
class Finding:
    """One thing worth saying about the registry. ``code`` is stable, ``message`` is not."""

    code: str
    level: str
    message: str
    cluster: str | None = None
    allocation: str | None = None

    def to_json(self) -> dict:
        return {
            "code": self.code,
            "level": self.level,
            "message": self.message,
            "cluster": self.cluster,
            "allocation": self.allocation,
        }


@dataclass(slots=True)
class DoctorReport:
    """Inventory plus findings — everything ``hpc doctor`` knows, before any formatting."""

    config_dir: str | None = None
    searched: list[str] = field(default_factory=list)
    clusters: list[ClusterConfig] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    today: date = field(default_factory=date.today)

    @property
    def exit_code(self) -> int:
        return 2 if any(f.level in (HARD, WARN) for f in self.findings) else 0

    def counts(self) -> dict[str, int]:
        return {lvl: sum(1 for f in self.findings if f.level == lvl) for lvl in (HARD, WARN, NOTE)}

    def to_json(self) -> dict:
        return {
            "config_dir": self.config_dir,
            "searched": self.searched,
            "today": self.today.isoformat(),
            "clusters": [_cluster_json(c, self.today) for c in self.clusters],
            "findings": [f.to_json() for f in self.findings],
            "counts": self.counts(),
            "exit_code": self.exit_code,
        }


def _cluster_json(cfg: ClusterConfig, today: date) -> dict:
    choice = select_allocation(cfg, today)
    return {
        "name": cfg.name,
        "kind": str(cfg.kind),
        "label": cfg.label,
        "ssh": cfg.ssh,
        "local": cfg.local,
        "fs_root": cfg.fs_root,
        "status": cfg.status,
        "status_note": cfg.status_note,
        "accounting": cfg.accounting,
        "has_budget_probe": bool(cfg.budget_probe),
        "node_overview": cfg.node_overview,
        "default_partition": cfg.default_partition,
        "internet_login": cfg.internet_login,
        "internet_compute": cfg.internet_compute,
        "current_allocation": choice.name,
        "error": cfg.error,
        "ignored_keys": cfg.ignored_keys,
        "source": cfg.source,
        "allocations": [
            {
                "name": name,
                "account": a.account,
                "fs_root": a.fs_root,
                "units": a.units,
                "limit": a.limit,
                "pool": a.pool,
                "ends": a.ends.isoformat() if a.ends else None,
                "current": a.current,
                "status": a.status,
                "state": allocation_state(a, today),
                "days_left": days_left(a, today),
            }
            for name, a in cfg.allocations.items()
        ],
    }


def _mentions(text: str, account: str) -> bool:
    """``account`` as a whole word of ``text`` (``proj-1`` is not a mention of ``proj-1-gpu``'s prefix)."""
    return re.search(rf"(?<![\w.@:-]){re.escape(account)}(?![\w.@:-])", text) is not None


def unprobed_allocations(cfg: ClusterConfig, today: date | None = None) -> list[str]:
    """Names of the live allocations whose account a literal-list ``budget_probe`` leaves out.

    Whether a probe enumerates accounts is read off its text: it does when it contains at least one
    of the cluster's account IDs (Vega's ``sreport … account=<a>,<b>``). A probe that
    contains none asks the site for whatever the user has (Deucalion's ``billing``, Meluxina's
    ``myquota``) and cannot leave one out. An ended grant is not reported: nothing is left to watch.
    """
    probe = cfg.budget_probe or ""
    accounts = {name: a.account for name, a in cfg.allocations.items() if a.account and valid_account(a.account)}
    if not any(_mentions(probe, account) for account in accounts.values()):
        return []
    return [
        name
        for name, account in accounts.items()
        if not _mentions(probe, account) and allocation_state(cfg.allocations[name], today) != "expired"
    ]


def _check_pools(clusters: list[ClusterConfig], out: list[Finding]) -> None:
    """A ``pool:`` names a cluster whose allocation, with the same account, holds the limit."""
    by_name = {cfg.name: cfg for cfg in clusters}
    for cfg in clusters:
        for name, alloc in cfg.allocations.items():

            def add(code: str, message: str) -> None:
                out.append(Finding(code=code, level=HARD, message=message, cluster=cfg.name, allocation=name))

            if alloc.pool is None:
                continue
            if alloc.limit is not None:
                add(
                    "POOL_AND_LIMIT",
                    f"`pool: {alloc.pool}` and `limit:` are both set — a pooled allocation has no limit of its own",
                )
            owner = by_name.get(alloc.pool)
            if owner is None:
                add("POOL_NO_CLUSTER", f"pool: {config._shown(alloc.pool)} is not a cluster in this registry")
                continue
            holders = [a for a in owner.allocations.values() if a.account == alloc.account]
            if not holders:
                add("POOL_NO_ACCOUNT", f"pool: {alloc.pool} has no allocation with account {config._shown(alloc.account)}")
            elif not any(a.limit is not None for a in holders):
                add("POOL_NO_LIMIT", f"pool: {alloc.pool}'s allocation for account {alloc.account} has no `limit:` to draw on")


def _check_cluster(cfg: ClusterConfig, today: date, out: list[Finding]) -> None:
    def add(code: str, level: str, message: str, allocation: str | None = None) -> None:
        out.append(Finding(code=code, level=level, message=message, cluster=cfg.name, allocation=allocation))

    # What the loader read around: an unknown key, an optional value it could not parse, a name that
    # is not the file's. Reported for a file that does not load as well.
    for problem in cfg.problems:
        add(problem.code, WARN, problem.message, problem.allocation)

    # A value left as the template or the site recipe ships it: the file looks complete and is not.
    for message in cfg.placeholders:
        add("PLACEHOLDER", HARD, message)

    if cfg.error:
        add("LOAD_FAILED", HARD, f"file does not load — {cfg.error}")
        return

    if cfg.scheduler_raw is not None and cfg.scheduler_raw not in ("slurm", "none"):
        add(
            "BAD_SCHEDULER",
            HARD,
            f"scheduler: {config._shown(cfg.scheduler_raw)} is not recognized (use 'slurm' or 'none'); treated as slurm",
        )

    if cfg.kind is Kind.SLURM:
        # fs_root is optional: nothing here reads it, it is listed for whoever submits jobs. A file
        # without one is complete. A value that is written down has to be usable in a job script.
        roots = [cfg.fs_root] + [a.fs_root for a in cfg.allocations.values()]
        if any(str(r).startswith("~") for r in roots if r):
            add(
                "FS_ROOT_TILDE",
                HARD,
                "a tilde fs_root on a SLURM cluster — SLURM does not expand it in #SBATCH --output "
                "and logs end up in a literal '~' directory. Use an absolute path.",
            )

    for name, alloc in cfg.allocations.items():
        if not alloc.account:
            add("ALLOC_NO_ACCOUNT", HARD, "allocation has no `account` — nothing to bill or query", name)
        elif not valid_account(alloc.account):
            add(
                "ALLOC_BAD_ACCOUNT",
                HARD,
                f"account {config._shown(alloc.account)} has characters outside [A-Za-z0-9._@:-] — not a SLURM "
                "account name, and the budget probe's account= lines could never match it",
                name,
            )
        state = allocation_state(alloc, today)
        left = days_left(alloc, today)
        if state == "expired":
            reason = f"ended {alloc.ends}" if alloc.ends else f"status: {alloc.status}"
            add("GRANT_EXPIRED", WARN, f"grant has ended ({reason})", name)
        elif state == "expiring":
            add("GRANT_EXPIRING", WARN, f"grant ends in {left} day(s) ({alloc.ends}) — plan the renewal", name)
        elif state == "unknown" and alloc.limit is not None:
            add(
                "GRANT_NO_ENDS",
                NOTE,
                "metered grant with no `ends` date — expiry is not checked here. Correct while none is "
                "confirmed; never guess one.",
                name,
            )

    choice = select_allocation(cfg, today)
    if choice.ambiguous:
        marked = [n for n in choice.candidates if cfg.allocations[n].current]
        if len(marked) > 1:
            add(
                "AMBIGUOUS_CURRENT",
                HARD,
                f"{len(marked)} allocations marked `current: true` ({', '.join(marked)}); at most one may be",
            )
        else:
            add(
                "AMBIGUOUS_NO_CURRENT",
                WARN,
                f"{len(choice.candidates)} live allocations ({', '.join(choice.candidates)}) and none marked "
                "`current: true` — there is no default account to submit with",
            )
    elif cfg.allocations and choice.name is None:
        add("NO_LIVE_ALLOCATION", WARN, "every declared grant has ended")

    if cfg.budget_probe and "{account}" in cfg.budget_probe:
        add(
            "PROBE_STALE_TEMPLATE",
            HARD,
            "budget_probe contains `{account}`, which is not substituted; write the account literally (the "
            "allocations name it), and have the probe print one `account=<name> used=... [limit=...] [unit=...]` "
            "line per account.",
        )

    for name in unprobed_allocations(cfg, today):
        add(
            "ALLOCATION_NOT_PROBED",
            WARN,
            f"account {cfg.allocations[name].account} is not in the budget_probe's account list — the probe "
            "never asks for it, so its usage is unknown (and reads as 0 % used where the probe prints an "
            "`account=*` line). Add it to the list in the probe.",
            name,
        )

    if is_disabled(cfg):
        add("DISABLED", NOTE, f"marked out of service — {cfg.status_note or cfg.status}")


# --------------------------------------------------------------------------- this machine
def unit_dir() -> Path:
    """Where ``install.sh`` copies the snapshot units."""
    return Path.home() / ".config" / "systemd" / "user"


def shipped_unit_dir() -> Path:
    """Where the snapshot units ship: ``contrib/systemd`` of the checkout this package runs from.
    It exists for an editable install (``install.sh``); a wheel carries no units to compare with."""
    return Path(__file__).resolve().parents[2] / "contrib" / "systemd"


def _enabled(unit: str) -> bool:
    return (ssh.systemctl_user("is-enabled", unit) or "").strip() in ("enabled", "enabled-runtime")


def _check_timer(out: list[Finding]) -> bool:
    """The snapshot timer: failing, or installed from an older checkout.
    Returns whether the timer is enabled. No ``systemctl`` or no user manager reads as "not installed"."""
    timer = _enabled(SNAPSHOT_TIMER)
    if timer:
        shown = ssh.systemctl_user(
            "show", SNAPSHOT_SERVICE, "-p", "Result", "-p", "ExecMainStatus", "-p", "ExecMainExitTimestamp"
        )
        state = dict(line.partition("=")[::2] for line in (shown or "").splitlines() if "=" in line)
        result = state.get("Result", "").strip()
        if result and result != "success":
            out.append(
                Finding(
                    code="TIMER_FAILING",
                    level=WARN,
                    message=f"{SNAPSHOT_TIMER} is enabled and the last run of {SNAPSHOT_SERVICE} failed (Result={result}, "
                    f"exit status {state.get('ExecMainStatus', '').strip() or '?'}, "
                    f"{state.get('ExecMainExitTimestamp', '').strip() or 'time unknown'}) — "
                    f"`journalctl --user -u {SNAPSHOT_SERVICE}` has the reason",
                )
            )
    # The installed units are a copy of the checkout's, so they go stale when the checkout changes.
    shipped = shipped_unit_dir()
    if shipped.is_dir():
        stale = [unit for unit in (SNAPSHOT_SERVICE, SNAPSHOT_TIMER) if _differs(unit_dir() / unit, shipped / unit)]
        if stale:
            out.append(
                Finding(
                    code="TIMER_STALE",
                    level=WARN,
                    message=f"the installed {' and '.join(stale)} differ from {shipped} — `./install.sh` reinstalls them",
                )
            )
    return timer


def _differs(installed: Path, shipped: Path) -> bool:
    """Both files exist and their bytes differ (a unit that was never installed is not stale)."""
    try:
        return installed.is_file() and shipped.is_file() and installed.read_bytes() != shipped.read_bytes()
    except OSError:
        return False


def _check_cache_age(now: datetime, out: list[Finding]) -> None:
    """With a timer enabled, a cache whose newest successful section is a day old means it is not running."""
    snapshot = cache.load_cache()
    stamps = [
        epoch(status.last_success_at)
        for server in (snapshot.servers if snapshot is not None else [])
        for status in (server.section_status or {}).values()
        if status.last_success_at is not None
    ]
    if stamps and epoch(now) - max(stamps) > CACHE_OLD_AFTER_S:
        hours = int((epoch(now) - max(stamps)) // 3600)
        out.append(
            Finding(
                code="CACHE_OLD",
                level=NOTE,
                message=f"a snapshot timer is enabled, but the newest successful probe in {cache.cache_path()} "
                f"is {hours} h old",
            )
        )


def _check_auth(cfg: ClusterConfig, now: datetime, out: list[Finding]) -> None:
    """What this machine's ssh files say about a login to a site whose authentication lapses by design."""
    alias = config.ssh_alias(cfg)
    if not cfg.auth_hint or not alias or cfg.error or is_disabled(cfg):
        return
    state = ssh.local_auth(alias)
    if state == ssh.AUTH_LAPSED:
        out.append(
            Finding(code="AUTH_LAPSED", level=NOTE, message=f"no login from this machine — {cfg.auth_hint}", cluster=cfg.name)
        )
    elif state == ssh.AUTH_VALID:
        expires = ssh.local_auth_expires(alias)
        if expires is not None:
            local = now.astimezone().replace(tzinfo=None)  # the certificate's times are naive local ones
            minutes = max(0, int((expires - local).total_seconds() // 60))
            out.append(
                Finding(
                    code="AUTH_EXPIRES",
                    level=NOTE,
                    message=f"login certificate valid for another {minutes // 60} h {minutes % 60:02d} min "
                    f"(until {expires:%Y-%m-%d %H:%M})",
                    cluster=cfg.name,
                )
            )


def _check_skill_drift(cfg: ClusterConfig, skills: Path, out: list[Finding]) -> None:
    """The comparison ``hpc add --from-skill <file>`` prints for an existing cluster, one note per field, against
    the cluster file of the job-submission skill.

    The file is looked up by this cluster's name, then by its ssh alias: a cluster may carry another name
    here than its launch-side file does, and the alias is what the two share.
    """
    if cfg.error:
        return
    stems = dict.fromkeys(stem for stem in (cfg.name, config.ssh_alias(cfg)) if stem)
    path = next((p for p in (skills / f"{stem}.yaml" for stem in stems) if p.is_file()), None)
    if path is None:
        return
    try:
        mapped = skillimport.map_skill(skillimport.read_skill(path), name=cfg.name)
    except skillimport.NotAClusterFile:
        return  # not the skill's cluster file for a SLURM cluster: nothing to compare
    except skillimport.SkillFileError as exc:
        message = f"not compared with the skill's cluster file — {exc}"
        out.append(Finding(code="SKILL_UNREADABLE", level=NOTE, message=message, cluster=cfg.name))
        return
    for row in skillimport.drift(mapped, cfg).rows:
        out.append(
            Finding(
                code="SKILL_DRIFT",
                level=NOTE,
                message=f"{row.field}: the skill's cluster file says {row.skill}, this registry {row.existing} ({path})",
                cluster=cfg.name,
            )
        )


def _check_file_names(directory: Path, out: list[Finding]) -> None:
    """Two kinds of cluster file are not loaded: one whose name does not end in exactly ``.yaml``
    (``x.yml``, ``x.YAML``), and one whose name before ``.yaml`` cannot be a server name (``my
    cluster.yaml``). A name starting with ``_`` is how a file is kept out on purpose, and is not reported."""
    try:
        paths = sorted(directory.iterdir())
    except OSError:
        return
    for path in paths:
        if path.suffix.lower() not in (".yaml", ".yml") or not path.is_file():
            continue
        if path.suffix != ".yaml":
            why = "only files whose names end in .yaml are"
        elif not path.stem.startswith("_") and not config.valid_name(path.stem):
            why = "the name before .yaml is the server's name: letters, digits, '_', '.' and '-', not starting with a sign"
        else:
            continue
        out.append(
            Finding(code="FILE_NOT_READ", level=WARN, message=f"{config.shown_key(path.name)} is not read: {why} — rename it")
        )


def check(directory: Path | None = None, today: date | None = None, now: datetime | None = None) -> DoctorReport:
    """Run every offline check and return the report. Reads files and asks this machine's own ssh and
    systemd tools (through ``probes.ssh``); touches no network."""
    today = today or date.today()
    now = now or datetime.now(timezone.utc)
    resolved = directory or config.config_dir()
    report = DoctorReport(
        config_dir=str(resolved) if resolved else None,
        searched=[str(d) for d in config.candidate_dirs()],
        today=today,
    )
    report.clusters = config.load_clusters(resolved)

    if resolved is None:
        report.findings.append(
            Finding(
                code="NO_CONFIG_DIR",
                level=HARD,
                message="no cluster config directory found — searched "
                + ", ".join(report.searched)
                + ". Start one with `hpc add NAME`, or with `mkdir -p ~/.config/compute/clusters` and"
                " `hpc example slurm > ~/.config/compute/clusters/NAME.yaml`.",
            )
        )
    elif not report.clusters:
        report.findings.append(
            Finding(code="EMPTY_CONFIG_DIR", level=HARD, message=f"{resolved} contains no cluster *.yaml files")
        )
    if resolved is not None:
        _check_file_names(resolved, report.findings)

    for cfg in report.clusters:
        _check_cluster(cfg, today, report.findings)
    _check_pools(report.clusters, report.findings)

    if _check_timer(report.findings):
        _check_cache_age(now, report.findings)
    skills = skillimport.skill_dir()
    for cfg in report.clusters:
        _check_auth(cfg, now, report.findings)
        if skills is not None:
            _check_skill_drift(cfg, skills, report.findings)

    report.findings.sort(key=lambda f: (_RANK[f.level], f.cluster or "", f.allocation or ""))
    return report
