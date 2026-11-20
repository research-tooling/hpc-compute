"""``hpc add [NAME] --from-skill PATH`` — onboard a cluster from the cluster file of the job-submission skill.

The job-submission skill is ``slurm-experiments``, an optional, separate Claude Code skill for
submitting SLURM jobs; ``hpc`` works without it. That skill keeps one YAML file per cluster (the
skill's cluster file), written down once someone had established its facts live: which account is
the default, where the project directory is, whether the compute nodes see the internet, how many
nodes of what GPU. The file is shaped for submitting jobs: it carries TRES billing weights,
wallclock caps, QOS lists and per-site prose. This module reads such a file and writes the small,
read-only subset ``hpc`` can act on, so nothing the skill already knows has to be found out again by
hand.

The import drops information, and says what it drops:

* Keys only the job-submission skill reads are dropped and named (one summary line), the same way
  ``hpc doctor`` names such keys in a cluster file of this tool.
* ``budget_probe`` is not translatable. The skill expresses quota as a command plus the name of a
  bash function that parses it; this tool needs one shell line printing ``used=/limit=/unit=``.
  So the stub is emitted enriched with both values as a starting point — never a guessed probe,
  because a probe that mis-parses without an error is worse than no budget at all.
* ``ssh`` is the hard field. The skill's cluster file stores a connection target (which may be a
  full host name, and may need a port other than 22); this tool stores an ``~/.ssh/config`` alias, a
  string that cannot carry a user, a port or a key. When the imported value cannot be trusted to work
  on its own, the file gets a TODO and the run gets a warning — and, when ``~/.ssh/config`` names the
  same host, the alias that already exists is used instead. A value that cannot be an alias at all is
  replaced by the server's name, with the same kind of TODO.

Every key and value from the skill's cluster file that a message prints is written as its escaped repr
when it holds a control character (``_show``, ``config.shown_key``), so none reaches the terminal.

Nothing here talks to a machine: with ``--from-skill`` alone the whole import is offline. Passing
``--ssh`` as well adds the live probe and merges the two sources, and every disagreement between
them is printed rather than silently resolved.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

from . import config
from .add import BUDGET_CONTRACT, Detected, comment_text, with_comment, yaml_scalar
from .config import ClusterConfig

#: Keys of the skill's cluster file this import uses. Everything else in the file is read only by the
#: job-submission skill (billing weights, wallclock caps, QOS lists, env strategy, prose notes) and is
#: reported as ignored rather than dropped in silence, so a typo in that file is still findable here.
CONSUMED_KEYS = frozenset(
    {
        "name",
        "display_name",
        "ssh_host",
        "ssh_port",
        "account_default",
        "account_alternatives",
        "partition_default",
        "default_chdir",
        "internet",
        "quota_command",
        "quota_parser",
        "quota_unit",
        "gpu_types_per_node",
    }
)

#: The skill's cluster file for a SLURM cluster has at least one of these. The check is on key presence,
#: not on value: ``partition_default: null`` is how the skill says "SLURM derives it from the
#: account", which is still a SLURM statement. A file with none of them is something else entirely
#: (a box, a template, the wrong path) and guessing ``scheduler: slurm`` for it would produce a
#: config that fails on the first probe.
SLURM_MARKERS = frozenset(
    {
        "account_default",
        "account_alternatives",
        "partition_default",
        "partition_alternatives",
        "qos_default",
        "qos_alternatives",
        "gpu_types_per_node",
        "wallclock_max_hours",
        "wallclock_max_hours_by_qos",
        "wallclock_default_hours",
        "cpus_per_task_default",
        "default_exclude",
        "login_nodes_regex",
        "account_to_partition_hint",
        "soft_concurrent_gpu_max",
    }
)

#: At or below this many nodes, "is the hardware idle" is a question worth a per-node table.
#: Above it the table is thousands of other people's nodes. Only ever a commented suggestion.
NODE_OVERVIEW_MAX_NODES = 8


#: Overrides where the cluster files of the job-submission skill are looked for (``skill_dir``).
SKILL_ENV = "COMPUTE_SKILL_CLUSTERS"
#: Where the ``slurm-experiments`` skill keeps one YAML per cluster, below the Claude configuration directory:
#: first as installed from the hpc-experiments repository, then as a skill of its own. The first that exists wins.
_SKILL_CLUSTERS = (
    ("skills", "hpc-experiments", "skills", "slurm-experiments", "resources", "clusters"),
    ("skills", "slurm-experiments", "resources", "clusters"),
)


def skill_dir() -> Path | None:
    """The directory of the skill's cluster files on this machine, or ``None`` when there is none.

    ``$COMPUTE_SKILL_CLUSTERS`` when set, else the first of the skill's locations (``_SKILL_CLUSTERS``)
    that exists under the Claude configuration directory (``$CLAUDE_CONFIG_DIR``, default ``~/.claude``).
    ``hpc add --from-skill`` is given a file by hand; this is for ``hpc doctor``, which compares every
    cluster that has one.
    """
    override = os.environ.get(SKILL_ENV)
    if override:
        root = Path(override).expanduser()
        return root if root.is_dir() else None
    claude = os.environ.get("CLAUDE_CONFIG_DIR")
    base = Path(claude).expanduser() if claude else Path.home() / ".claude"
    return next((base.joinpath(*parts) for parts in _SKILL_CLUSTERS if base.joinpath(*parts).is_dir()), None)


class SkillFileError(Exception):
    """The path is not a usable cluster file of the skill; the message says what to do about it."""


class NotAClusterFile(SkillFileError):
    """The file reads, but it is not the skill's cluster file for a SLURM cluster (a box, a template)."""


# --------------------------------------------------------------------------- reading the skill file
@dataclass(slots=True)
class SkillCluster:
    """The skill's cluster file reduced to the facts this tool can use. Every field degrades to None."""

    path: str
    name: str | None = None
    display_name: str | None = None
    ssh_host: str | None = None
    ssh_port: int | None = None
    account_default: str | None = None
    account_alternatives: list[str] = field(default_factory=list)
    partition_default: str | None = None
    default_chdir: str | None = None
    internet_login: bool | None = None
    internet_compute: bool | None = None
    quota_command: str | None = None
    quota_parser: str | None = None
    quota_unit: str | None = None
    gpu_types: dict[str, dict] = field(default_factory=dict)
    ignored_keys: list[str] = field(default_factory=list)

    @property
    def accounts(self) -> list[str]:
        """Default account first, then the alternatives — order is what makes the default findable."""
        out = [a for a in [self.account_default, *self.account_alternatives] if a]
        return list(dict.fromkeys(out))


def _text(value: object) -> str | None:
    if value is None or isinstance(value, (dict, list)):
        return None
    text = str(value).strip()
    return text or None


def _str_list(value: object) -> list[str]:
    """A YAML sequence of names. Tolerates a bare string, a mapping, and anything odd (-> nothing)."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        return [str(k) for k in value]
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if _text(v)]
    return []


def _port(value: object) -> int | None:
    """A TCP port (1 to 65535), or ``None``."""
    try:
        port = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return port if 0 < port < 65536 else None


def _bool(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def read_skill(path: Path) -> SkillCluster:
    """Parse a cluster file of the job-submission skill. Raises ``SkillFileError``; never raises anything else.

    The file is untrusted in the sense that it may be missing any key or carry a value of the wrong
    shape — an import is not the moment to discover that a null crashes the tool.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SkillFileError(f"cannot read {path} — {exc}") from exc
    except UnicodeDecodeError as exc:
        raise SkillFileError(f"cannot read {path} — it is not UTF-8 text ({exc.reason} at byte {exc.start})") from exc
    try:
        data = yaml.safe_load(raw) or {}
    except (yaml.YAMLError, ValueError) as exc:  # ValueError: a date PyYAML cannot build (`2027-13-01`)
        raise SkillFileError(f"{path} is not valid YAML — {config.shown_lines(str(exc))}") from exc
    except RecursionError as exc:
        raise SkillFileError(f"{path} is nested too deeply to read") from exc
    if not isinstance(data, dict):
        raise NotAClusterFile(f"{path}: the top level is not a mapping — this is not a cluster file")
    if not SLURM_MARKERS & set(data):
        raise NotAClusterFile(
            f"{path} carries no SLURM markers (none of account_default, partition_default, "
            "gpu_types_per_node, qos_default, … are present) — it does not look like a cluster file of the "
            "job-submission skill. Only SLURM clusters can be imported; write a workstation's file by hand with "
            "`hpc example box`."
        )

    internet = data.get("internet") if isinstance(data.get("internet"), dict) else {}
    gpu_types = data.get("gpu_types_per_node")
    return SkillCluster(
        path=str(path),
        name=_text(data.get("name")),
        display_name=_text(data.get("display_name")),
        ssh_host=_text(data.get("ssh_host")),
        ssh_port=_port(data.get("ssh_port")),
        account_default=_text(data.get("account_default")),
        account_alternatives=_str_list(data.get("account_alternatives")),
        partition_default=_text(data.get("partition_default")),
        default_chdir=_text(data.get("default_chdir")),
        internet_login=_bool(internet.get("login")),
        internet_compute=_bool(internet.get("compute")),
        quota_command=_text(data.get("quota_command")),
        quota_parser=_text(data.get("quota_parser")),
        quota_unit=_text(data.get("quota_unit")),
        gpu_types={str(k): v for k, v in gpu_types.items() if isinstance(v, dict)} if isinstance(gpu_types, dict) else {},
        ignored_keys=sorted(config.shown_key(k) for k in data if k not in CONSUMED_KEYS),
    )


# --------------------------------------------------------------------------- ~/.ssh/config lookup
@dataclass(slots=True)
class SshStanza:
    """One ``Host`` block, as much of it as this lookup needs."""

    alias: str
    hostname: str | None = None
    port: int | None = None


_SSH_SPLIT = re.compile(r"[\s=]+")


def ssh_config_path() -> Path:
    return Path.home() / ".ssh" / "config"


def read_ssh_config(path: Path | None = None) -> list[SshStanza]:
    """``Host`` stanzas from ``~/.ssh/config``, read-only. A missing/unreadable file is ``[]``.

    ``Include`` is not followed and wildcard patterns are skipped: this only ever
    powers a suggestion, so a miss costs a warning the user was going to get anyway, while a wrong
    hit would put a bad alias in a config file. ``Match`` blocks end the current stanza — their
    conditions are not evaluated here.
    """
    path = path or ssh_config_path()
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    out: list[SshStanza] = []
    current: list[SshStanza] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = _SSH_SPLIT.split(stripped)
        keyword = parts[0].lower()
        values = [p for p in parts[1:] if p]
        if keyword == "host":
            current = [SshStanza(alias=v) for v in values if not set(v) & {"*", "?", "!"}]
            out.extend(current)
        elif keyword == "match":
            current = []
        elif keyword == "hostname" and values:
            for stanza in current:
                stanza.hostname = values[0]
        elif keyword == "port" and values:
            for stanza in current:
                stanza.port = _port(values[0])
    return out


def alias_named(stanzas: list[SshStanza], name: str) -> SshStanza | None:
    return next((s for s in stanzas if s.alias == name), None)


def alias_for_hostname(stanzas: list[SshStanza], hostname: str) -> SshStanza | None:
    lowered = hostname.lower()
    return next((s for s in stanzas if (s.hostname or "").lower() == lowered), None)


# --------------------------------------------------------------------------- the mapping
@dataclass(slots=True)
class MappedAllocation:
    """One grant, as far as the skill's cluster file can define one: an account and maybe its directory."""

    name: str
    account: str
    fs_root: str | None = None
    current: bool = False
    note: str | None = None


@dataclass(slots=True)
class Mapped:
    """Everything the generated file will say, plus what the human has to be told about it."""

    name: str
    ssh: str
    source: str
    label: str | None = None
    ssh_todo: str | None = None  # why the ssh value cannot be trusted as-is (None = it can)
    fs_root: str | None = None
    fs_root_from: str = "skill"  # skill | probe | none — drives the comment and the drift report
    fs_root_raw: str | None = None  # the unresolved default_chdir, when it could not be resolved
    allocations: list[MappedAllocation] = field(default_factory=list)
    partition: str | None = None
    partition_from: str = "skill"
    internet_login: bool | None = None
    internet_compute: bool | None = None
    quota_command: str | None = None
    quota_parser: str | None = None
    quota_unit: str | None = None
    node_lines: list[str] = field(default_factory=list)
    total_nodes: int | None = None
    ignored_keys: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # what was resolved, and how
    differences: list[str] = field(default_factory=list)  # skill vs live probe, never resolved silently

    @property
    def current_account(self) -> str | None:
        return next((a.account for a in self.allocations if a.current), None)


def _resolve_chdir(default_chdir: str | None, account: str | None) -> tuple[str | None, str | None]:
    """``default_chdir`` with ``{account}`` filled in -> ``(path, unresolved_raw)``.

    The trailing slash goes: every other ``fs_root`` in the registry is written without one, and a
    path that differs only by its slash reads as drift on every comparison.
    """
    if not default_chdir:
        return None, None
    resolved = default_chdir.replace("{account}", account) if account else default_chdir
    if "{" in resolved:
        # An unresolved placeholder ({account} with no account, or one only the skill fills in, like {user}).
        return None, default_chdir
    return resolved.rstrip("/") or "/", None


def _node_lines(gpu_types: dict[str, dict]) -> tuple[list[str], int]:
    """The trailing node-reference comment, and the total node count behind it.

    An entry with no ``nodes:`` key is one node (that is how the skill's cluster file writes a cluster
    whose entries are named machines rather than partitions), so the total is never zero when the
    file described any hardware at all.
    """
    lines: list[str] = []
    total = 0
    for key, raw_spec in gpu_types.items():
        # Only plain values are written: a list or mapping (perhaps built from YAML aliases) is left out.
        spec = {k: v for k, v in raw_spec.items() if not isinstance(v, (list, dict, set))}
        nodes = spec.get("nodes")
        countable = isinstance(nodes, (int, float)) and not isinstance(nodes, bool) and math.isfinite(nodes) and nodes >= 0
        count = int(nodes) if countable else 1
        total += count
        bits = [f"{count} node{'s' if count != 1 else ''}"]
        if spec.get("gpus") and spec.get("model"):
            vram = f" {spec['vram_gb']} GB" if spec.get("vram_gb") else ""
            bits.append(f"{spec['gpus']}x {spec['model']}{vram}")
        if spec.get("cpus_per_node"):
            bits.append(f"{spec['cpus_per_node']} threads/node")
        if spec.get("ram_gb"):
            bits.append(f"{spec['ram_gb']} G RAM/node")
        if spec.get("owner"):
            bits.append(f"owner {spec['owner']}")
        lines.append(f"# {comment_text(key)}: {comment_text(', '.join(bits))}")
        if spec.get("note"):
            lines.append(f"#   {comment_text(spec['note'])}")
    return lines, total


def map_skill(
    skill: SkillCluster,
    *,
    name: str | None = None,
    ssh_override: str | None = None,
    det: Detected | None = None,
    stanzas: list[SshStanza] | None = None,
) -> Mapped:
    """The facts of the skill's cluster file (plus, optionally, a live probe) -> what this tool will write down.

    Merge rule, when a probe is supplied: the skill's file wins for what a probe cannot judge — most of all
    ``fs_root``, because the skill's working directory is chosen against site policy that ``$HOME``
    knows nothing about (a 2 GB home quota with the real work on a project filesystem is the normal
    case, and importing ``$HOME`` there would fill a quota-boxed directory with logs). The probe wins
    where the skill's file is silent. Anything the two disagree on is recorded in ``differences`` and
    printed — never quietly resolved.
    """
    stanzas = stanzas if stanzas is not None else read_ssh_config()
    resolved_name = name or skill.name
    if not resolved_name:
        raise SkillFileError(f"{skill.path} has no `name:` — pass the name explicitly: `hpc add NAME --from-skill …`")

    out = Mapped(
        name=resolved_name,
        ssh=resolved_name,
        source=skill.path,
        label=skill.display_name,
        internet_login=skill.internet_login,
        internet_compute=skill.internet_compute,
        quota_command=skill.quota_command,
        quota_parser=skill.quota_parser,
        quota_unit=skill.quota_unit,
        ignored_keys=skill.ignored_keys,
    )
    _map_ssh(skill, out, ssh_override=ssh_override, stanzas=stanzas)
    _map_fs_root(skill, out, det=det)
    _map_allocations(skill, out, det=det)
    _map_partition(skill, out, det=det)
    out.node_lines, total = _node_lines(skill.gpu_types)
    out.total_nodes = total or None
    return out


def _map_ssh(skill: SkillCluster, out: Mapped, *, ssh_override: str | None, stanzas: list[SshStanza]) -> None:
    """Turn a connection target into an ssh alias, or say why the value needs a human."""
    if ssh_override:
        out.ssh = ssh_override
        out.notes.append(f"ssh: using the alias given on the command line ({_show(ssh_override)})")
        return

    host = skill.ssh_host or out.name
    port = skill.ssh_port
    needs_alias = ("." in host) or (port is not None and port != 22)
    port_bit = f", and the site needs port {port}" if port is not None and port != 22 else ""
    stanza = alias_named(stanzas, host)
    match = None if stanza is not None else alias_for_hostname(stanzas, host)
    alias = host if match is None else match.alias

    if not config.SSH_ALIAS_RE.fullmatch(alias):
        # The loader refuses a file whose alias is outside this alphabet, so the server's name, which
        # always fits it, is written instead.
        where = "" if match is None else f" (the Host block in ~/.ssh/config for {config.shown_key(host)})"
        out.ssh = out.name
        out.ssh_todo = (
            f"{config._shown(alias)}{where} cannot be an ssh alias here: letters, digits and . _ @ - only, not "
            f"starting with '-'{port_bit}. The server's name is written instead — add a Host block named "
            f"{out.name} to ~/.ssh/config, or put the alias of another block here."
        )
        return
    out.ssh = alias

    if stanza is not None:
        # The skill's cluster file already stores an alias, and it is one this machine knows. Nothing to
        # fix — unless the site needs a port other than 22 that the stanza does not set.
        if port is not None and port != 22 and stanza.port != port:
            out.ssh_todo = (
                f"the skill's cluster file says port {port}, and the `Host {host}` block in ~/.ssh/config does not "
                f"set it. `ssh:` is only an alias — add `Port {port}` to that block."
            )
        else:
            out.notes.append(f"ssh: `{host}` is a Host block in ~/.ssh/config — imported as-is")
        return

    if match is not None:
        out.notes.append(f"ssh: {_show(host)} is HostName of the `{match.alias}` block in ~/.ssh/config — using that alias")
        return

    if needs_alias:
        why = "an FQDN, not an alias" if "." in host else "an alias this machine does not define"
        out.ssh_todo = (
            f"{host} is {why}{port_bit}. `ssh:` here is one string and cannot carry a user, a port or a key — "
            f"add a Host block for this cluster to ~/.ssh/config and put its alias here."
        )


def _map_fs_root(skill: SkillCluster, out: Mapped, *, det: Detected | None) -> None:
    resolved, unresolved = _resolve_chdir(skill.default_chdir, skill.account_default)
    probe_home = det.home if det else None
    if resolved:
        out.fs_root, out.fs_root_from, out.fs_root_raw = resolved, "skill", None
        if probe_home and probe_home != resolved:
            out.differences.append(
                f"differs: fs_root — skill {_show(resolved)} · probe {_show(probe_home)} (kept "
                "skill: the skill's working directory is chosen against site policy, $HOME often carries a small quota)"
            )
        return
    if probe_home:
        out.fs_root, out.fs_root_from = probe_home, "probe"
        out.notes.append(
            f"fs_root: the skill's cluster file records no default_chdir — took $HOME ({_show(probe_home)}) from the probe"
        )
        return
    out.fs_root, out.fs_root_from, out.fs_root_raw = None, "none", unresolved or skill.default_chdir


def _map_allocations(skill: SkillCluster, out: Mapped, *, det: Detected | None) -> None:
    """One block per account of the skill's cluster file; the default account is the one marked ``current``."""
    for account in skill.accounts:
        if not config.valid_account(account):
            out.notes.append(
                f"account {config._shown(account)} dropped: characters outside [A-Za-z0-9._@:-] cannot sit on a "
                "shell command line"
            )
            continue
        fs_root, _ = _resolve_chdir(skill.default_chdir, account)
        out.allocations.append(
            MappedAllocation(
                name=account,
                account=account,
                # Only when the accounts have different directories is a per-allocation
                # fs_root information rather than repetition of the cluster-level one.
                fs_root=fs_root if (skill.default_chdir and "{account}" in skill.default_chdir) else None,
                current=account == skill.account_default,
            )
        )

    if det is None:
        return
    known = {a.account for a in out.allocations}
    extra = [a for a in det.accounts if a not in known]
    if extra:
        for account in extra:
            fs_root, _ = _resolve_chdir(skill.default_chdir, account)
            out.allocations.append(
                MappedAllocation(
                    name=account,
                    account=account,
                    fs_root=fs_root if (skill.default_chdir and "{account}" in skill.default_chdir) else None,
                    note="found by the live probe, not listed in the skill's cluster file",
                )
            )
        out.differences.append(
            f"differs: accounts — skill {', '.join(sorted(known)) or '(none)'} · probe {', '.join(det.accounts)} "
            f"(added {', '.join(extra)}: the probe is authoritative about membership)"
        )
    missing = [a for a in known if det.accounts and a not in det.accounts]
    if missing:
        out.differences.append(
            f"differs: accounts — the skill's cluster file lists {', '.join(sorted(missing))}, which the probe does not "
            "report for this user (kept: an account may be visible to the job-submission skill only)"
        )


def _map_partition(skill: SkillCluster, out: Mapped, *, det: Detected | None) -> None:
    probe_partition = det.default_partition if det else None
    if skill.partition_default and not config.PARTITION_RE.fullmatch(skill.partition_default):
        out.notes.append(
            f"defaults.partition: {config._shown(skill.partition_default)} dropped — not a partition name "
            "(letters, digits and . _ + - only, not starting with '-')"
        )
    elif skill.partition_default:
        out.partition, out.partition_from = skill.partition_default, "skill"
        if probe_partition and probe_partition != skill.partition_default:
            out.differences.append(
                f"differs: defaults.partition — skill {skill.partition_default} · probe {probe_partition} "
                "(kept skill: the job-submission skill names the partition it submits to)"
            )
        return
    if probe_partition:
        out.partition, out.partition_from = probe_partition, "probe"
        out.notes.append(
            f"defaults.partition: the skill's cluster file leaves it null — took {probe_partition} from the probe"
        )


# --------------------------------------------------------------------------- YAML generation
def _fs_root_block(mapped: Mapped) -> list[str]:
    tilde = "# SLURM does not expand '~' in #SBATCH --output, so this must stay an absolute path."
    if mapped.fs_root and mapped.fs_root_from == "skill":
        return [
            "# From `default_chdir` in the skill's cluster file, with {account} resolved. This is where work",
            "# actually happens on this cluster, which is not always $HOME — a home directory under a",
            "# small quota with the real project directory elsewhere is the normal case, so a probed",
            "# $HOME would be the wrong answer here even though it is a real path.",
            tilde,
            f"fs_root: {yaml_scalar(mapped.fs_root)}",
        ]
    if mapped.fs_root and mapped.fs_root_from == "probe":
        return [
            "# The skill's cluster file sets `default_chdir: null` (the workdir is per-project there), so this",
            "# is $HOME from the live probe. Point it at the project filesystem if $HOME is quota-boxed.",
            tilde,
            f"fs_root: {yaml_scalar(mapped.fs_root)}",
        ]
    raw = f" (it reads {config._shown(mapped.fs_root_raw)}, which has no value to fill in)" if mapped.fs_root_raw else ""
    return [
        f"# The skill's cluster file has no usable `default_chdir` for this cluster{raw} — the workdir",
        "#   is chosen per project there, so there is nothing to import. fs_root is optional: set it to",
        "#   the absolute path of the project filesystem if `hpc doctor` should list it.",
        tilde,
        "# fs_root: /absolute/path",
    ]


def _allocations_block(mapped: Mapped) -> list[str]:
    if not mapped.allocations:
        return [
            with_comment("# allocations:", "# TODO: the skill's cluster file names no account. Add one per grant:"),
            "#   <grant-name>:",
            "#     account: <slurm-account>",
            "#     current: true",
        ]
    units_hint = (
        f"# TODO: the skill's cluster file says quota_unit: {config._shown(mapped.quota_unit)} —"
        if mapped.quota_unit
        else "# TODO: what this site meters — the skill's cluster file does not"
    )
    units_hint_2 = (
        "#       confirm it against the budget probe before writing it."
        if mapped.quota_unit
        else "#       record it. Never write a unit that has not been checked."
    )
    out = ["allocations:"]
    for alloc in mapped.allocations:
        out.append(f"  {yaml_scalar(alloc.name)}:")
        out.append(f"    account: {yaml_scalar(alloc.account)}")
        if alloc.fs_root:
            fs_root = f"    fs_root: {yaml_scalar(alloc.fs_root)}"
            out.append(with_comment(fs_root, "# default_chdir, resolved for this account"))
        if alloc.current:
            out.append(with_comment("    current: true", "# `account_default` in the skill's cluster file"))
        elif alloc.note:
            out.append(with_comment("    #", f"# {comment_text(alloc.note)}"))
        out.append(with_comment("    # units: node-h", units_hint))
        out.append(with_comment("    #", units_hint_2))
        out.append(with_comment("    # limit: 1000", "# TODO: the grant's ceiling, from the grant letter — the"))
        out.append(with_comment("    #", "#       skill's cluster file does not carry one."))
        out.append(with_comment("    # ends: 2027-07-31", "# TODO: omit while the end date is not confirmed —"))
        out.append(with_comment("    #", "#       never guess one."))
        out.append(with_comment("    # resets: monthly", "# TODO: only when `limit` is refilled every month"))
    return out


def _budget_block(mapped: Mapped) -> list[str]:
    """The budget stub, enriched with what the skill's cluster file says about quota on this site."""
    lead = [
        "# The budget probe cannot be imported: the job-submission skill runs a site command and hands the",
        "# output to a named bash function, while this tool needs one shell line printing the contract",
        "# below. Start from the skill's command, and from what its parser function reads off it:",
    ]
    if mapped.quota_command:
        lead.append(f"#   quota_command: {yaml_scalar(mapped.quota_command, quoted=True)}")
        lead.append(f"#   quota_parser:  {comment_text(mapped.quota_parser or '(none)')}")
    else:
        lead.append("#   quota_command: null — the job-submission skill does not meter this site. That usually")
        lead.append("#   means fairshare scheduling: `sshare` is then the probe to write (see the example).")
    return [*lead, *BUDGET_CONTRACT]


def _node_block(mapped: Mapped) -> list[str]:
    if not mapped.node_lines:
        return []
    out = [
        "# --- node reference (imported from `gpu_types_per_node` in the skill's cluster file) --------",
        *mapped.node_lines,
    ]
    if mapped.total_nodes and mapped.total_nodes <= NODE_OVERVIEW_MAX_NODES:
        scope = f"[{yaml_scalar(mapped.partition)}]" if mapped.partition else "true"
        out += [
            "#",
            f"# {mapped.total_nodes} node(s) in total — few enough that 'is the hardware busy right now' has an",
            "# actionable answer, so a per-node table would be worth having here. It stays a suggestion:",
            "# uncomment it once this is a cluster you want to watch node by node.",
        ]
        if not mapped.partition:
            out.append("# (`true` means every partition — the skill's cluster file records no default one.)")
        out.append(f"# node_overview: {scope}")
    return out


def generate_yaml(mapped: Mapped, *, today: date | None = None) -> str:
    """The config file for an imported cluster. Deterministic — the golden-file test depends on it."""
    stamp = (today or date.today()).isoformat()
    out = [
        f"# {comment_text(mapped.name)} — written by `hpc add --from-skill` on {stamp}, imported from the cluster",
        f"# file of the `slurm-experiments` skill at {comment_text(mapped.source)}.",
        "# That file is written for submitting jobs (billing weights, wallclock caps, QOS rules, node specs);",
        "# only the facts this read-only tool can act on were taken. Everything commented out needs a human.",
        "# `hpc doctor` validates this file offline and names the exact key at fault.",
        f"name: {yaml_scalar(mapped.name)}",
        "scheduler: slurm",
    ]
    if mapped.ssh_todo:
        out += [
            with_comment(f"ssh: {yaml_scalar(mapped.ssh)}", "# TODO: this is not usable as written —"),
        ]
        out += [f"#   {line}" for line in _wrap(comment_text(mapped.ssh_todo), 92)]
    else:
        out.append(f"ssh: {yaml_scalar(mapped.ssh)}")
    if mapped.label:
        # `display_name` is the skill's cosmetic choice, so it is offered rather than applied:
        # what a fleet row should be called is a decision per tool, not a fact about the cluster.
        out.append(
            with_comment(
                f"# label: {yaml_scalar(mapped.label, quoted=True)}",
                "# `display_name` there — uncomment to show it instead of the name",
            )
        )
    out += ["", *_fs_root_block(mapped), ""]

    if mapped.internet_login is not None or mapped.internet_compute is not None:
        out.append("internet:")
        if mapped.internet_login is not None:
            out.append(
                with_comment(f"  login: {str(mapped.internet_login).lower()}", "# can the login node reach the internet?")
            )
        if mapped.internet_compute is not None:
            out.append(
                with_comment(f"  compute: {str(mapped.internet_compute).lower()}", "# and the compute nodes at job runtime?")
            )
        out.append("")
    else:
        out += [
            with_comment("# internet:", "# TODO: the skill's cluster file has no `internet:` block."),
            with_comment("#   login: true", "#       Both answers are a one-line ssh check."),
            "",
        ]

    out += [*_allocations_block(mapped), ""]

    if mapped.partition:
        source = "skill's cluster file" if mapped.partition_from == "skill" else "live probe"
        out += [
            "defaults:",
            with_comment(
                f"  partition: {yaml_scalar(mapped.partition)}", f"# from the {source}; scope for `hpc nodes <name>`"
            ),
            "",
        ]

    out += [*_budget_block(mapped), ""]
    out += ["# accounting: \"how time is billed here — the skill's cluster file knows (TRES weights, node-exclusive"]
    out += ['#   partitions); it is one human sentence and is not machine-translated."']
    node_block = _node_block(mapped)
    if node_block:
        out += ["", *node_block]
    return "\n".join(out) + "\n"


def _wrap(text: str, width: int) -> list[str]:
    """Minimal greedy wrap — the generated file is read by a human in a terminal."""
    words, lines, current = text.split(), [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and len(candidate) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


# --------------------------------------------------------------------------- drift
@dataclass(slots=True)
class DriftRow:
    """One mapped field where the skill's cluster file and this tool's cluster file no longer agree."""

    field: str
    skill: str
    existing: str

    def line(self) -> str:
        return f"differs: {self.field} — skill {self.skill} · hpc {self.existing}"


@dataclass(slots=True)
class DriftReport:
    """Whether the two cluster files of a cluster still agree, field by field."""

    rows: list[DriftRow] = field(default_factory=list)
    silent: list[str] = field(default_factory=list)  # fields the skill's cluster file says nothing about

    @property
    def exit_code(self) -> int:
        return 2 if self.rows else 0


def _show(value: object) -> str:
    """A field's value as a drift row prints it: as written, or quoted and cut when it holds a control character."""
    if value is None:
        return "(unset)"
    if isinstance(value, bool):
        return str(value).lower()
    text = str(value)
    return config._shown(text) if config.has_control(text) else text


def drift(mapped: Mapped, cfg: ClusterConfig) -> DriftReport:
    """Compare the mapped fields against what the existing hpc config already says.

    A field the skill's cluster file has no value for is not drift but silence: reporting it would
    put a line on every import for every cluster whose file of the skill leaves ``default_chdir`` or
    ``partition_default`` null, as it may. Those land in ``silent`` instead, which does not affect the
    exit code.
    """
    report = DriftReport()
    skill_accounts = sorted(a.account for a in mapped.allocations)
    existing_accounts = sorted(a.account for a in cfg.allocations.values() if a.account)
    # `.alloc` is None when the existing file is ambiguous (several grants marked current) — that is
    # the existing file's problem, reported by `hpc doctor`, not a difference between registries.
    existing_current = config.select_allocation(cfg).alloc
    checks: list[tuple[str, object, object]] = [
        ("name", mapped.name, cfg.name),
        ("ssh", mapped.ssh, cfg.ssh),
        ("fs_root", mapped.fs_root if mapped.fs_root_from == "skill" else None, cfg.fs_root),
        ("defaults.partition", mapped.partition if mapped.partition_from == "skill" else None, cfg.default_partition),
        ("internet.login", mapped.internet_login, cfg.internet_login),
        ("internet.compute", mapped.internet_compute, cfg.internet_compute),
        ("accounts", ", ".join(skill_accounts) or None, ", ".join(existing_accounts) or None),
        ("current account", mapped.current_account, existing_current.account if existing_current else None),
    ]
    for name, skill_value, existing_value in checks:
        if skill_value is None:
            report.silent.append(name)
        elif skill_value != existing_value:
            report.rows.append(DriftRow(field=name, skill=_show(skill_value), existing=_show(existing_value)))
    return report
