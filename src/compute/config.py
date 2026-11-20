"""Read the cluster registry — ``<config-dir>/<name>.yaml`` -> typed ``ClusterConfig``.

Directory resolution takes the first directory that exists and stops; directories are never
merged, so the one directory found holds the whole registry:

    $COMPUTE_CONFIG_DIR  ->  ~/.config/compute/clusters/

Cluster files written for the job-submission skill (``slurm-experiments``, a separate Claude Code
skill) load here unedited. Those files also carry keys only the job-submission skill reads
(``transfer_node``, ``cuda_module``, ``umask``, ...), which this read-only tool has no use for. Such
keys are collected into ``ignored_keys`` and dropped silently at load time: ``hpc doctor`` is the one
place they are listed, so a typo is still findable but a check of all servers never warns about a
key that only job submission uses. A key that is neither read here nor one of those, an optional value
that does not parse, and a printed text value that carries a control character are recorded in
``problems`` and become ``hpc doctor`` warnings. A value that still holds a placeholder of a template
or site recipe is recorded in ``placeholders``.

Everything except ``ssh`` is optional and degrades: a file containing only ``ssh: <alias>``
produces a usable (sparse) cluster. Missing config is a thinner display, never an error.
"""

from __future__ import annotations

import math
import os
import re
import reprlib
import socket
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from functools import lru_cache
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path

import yaml

from .model import OUT_OF_SERVICE, Kind, ServerSnapshot
from .probes import ssh

CONFIG_ENV = "COMPUTE_CONFIG_DIR"

#: Top-level keys this tool reads. Everything else in a file is a key only the job-submission skill
#: reads (or a typo) and lands in ``ClusterConfig.ignored_keys``.
KNOWN_KEYS = frozenset(
    {
        "name",
        "scheduler",
        "ssh",
        "ssh_multiplex",
        "local",
        "fs_root",
        "status",
        "status_note",
        "auth_hint",
        "accounting",
        "allocations",
        "budget_cmd",
        "budget_probe",
        "budget_min_interval",
        "budget_interval",
        "probe_min_interval",
        "probe_interval",
        "node_overview",
        "internet",
        "defaults",  # only `defaults.partition` is read (fallback for the per-node table)
        "label",
    }
)

#: Top-level keys only the job-submission skill reads: a cluster file written for it carries them, and this
#: tool does not read them. A key in neither list is an unknown key (most likely a typo) and becomes an
#: ``UNKNOWN_KEY`` finding in ``hpc doctor``.
LAUNCH_ONLY_KEYS = frozenset(
    {
        "transfer_node",
        "cuda_module",
        "cuda_home",
        "module_init",
        "unset_slurm_env",
        "partitions",  # not read, but its names are still checked against PARTITION_RE
        "partition_time_caps",
        "umask",
        "max_gpus_per_job",
        "min_cpus_per_gpu",
        "uv_bin",
        "env_build_wrapper",
    }
)

#: The keys of one entry under ``allocations:`` and of ``internet:``. ``defaults:`` is not listed:
#: everything in it except ``partition`` is read only by the job-submission skill.
ALLOCATION_KEYS = frozenset({"account", "fs_root", "units", "limit", "ends", "resets", "current", "status", "pool"})
#: The values of ``resets``: how often the site sets ``used`` back to zero.
RESETS = frozenset({"monthly"})
INTERNET_KEYS = frozenset({"login", "compute"})

#: A server name is also the name of its file (``<name>.yaml``) and the default ssh alias, so it may not
#: carry a path separator, and may not start with ``.`` or ``-`` (a hidden file, an option) or ``_`` (a
#: file this loader skips).
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")

#: A partition name is written unquoted into ``sinfo -p`` and the ssh alias is an argument of ssh
#: itself, so both are held to a small alphabet and may not start with ``-`` (an option). An alias
#: may be ``user@host``. A value outside it is a load error for that cluster, not something to quote.
PARTITION_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*")
SSH_ALIAS_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*")

#: SLURM account names are written literally inside ``budget_probe`` shell one-liners, so an account
#: sits on a command line. Anything outside this alphabet is a doctor finding rather than escaped: a
#: shell metacharacter here would be a command injection.
ACCOUNT_RE = re.compile(r"[A-Za-z0-9._@:-]+")

#: Grants counted as gone. An explicit status always wins over the ``ends`` date.
DEAD_STATUS = frozenset({"expired", "disabled", "access_expired"})

#: A grant is "expiring" at this many days left or fewer.
EXPIRY_WARN_DAYS = 30

#: Probe gate defaults (``gate.py``), in seconds. ``*_MIN_INTERVAL_S`` is the hard floor between two
#: attempts on one server that no flag bypasses; ``*_INTERVAL_S`` is what a general pass (bare ``hpc``,
#: the timer, ``serve --refresh``) waits. A cluster's queue and nodes are read on a login node, so at
#: most one pass a minute; an interactive GPU box is not a login node. The budget has its own pair:
#: the floor (``budget_min_interval``; 0 switches it off) exists for rate-limited quota tools, and
#: the interval is 780 and not 900 so that a jittered 15-minute timer tick does not skip every other time.
SLURM_MIN_INTERVAL_S = 30.0
SLURM_INTERVAL_S = 60.0
BOX_MIN_INTERVAL_S = 10.0
BOX_INTERVAL_S = 10.0
BUDGET_MIN_INTERVAL_S = 20.0
BUDGET_INTERVAL_S = 780.0


def valid_account(account: str) -> bool:
    """True when ``account`` is safe to sit literally on a shell command line."""
    return bool(ACCOUNT_RE.fullmatch(account or ""))


def valid_name(name: object) -> bool:
    """True when ``name`` can be a server name, and so the name of a file in the config directory."""
    return isinstance(name, str) and NAME_RE.fullmatch(name) is not None


@dataclass(slots=True)
class Allocation:
    """One grant on a cluster: a SLURM account, its filesystem, and what it is allowed to spend.

    A cluster outlives any single grant and can carry several at once (a dead one kept only to
    read results back, the live one, a colleague's). ``current: true`` marks the one to bill.
    """

    account: str | None = None
    fs_root: str | None = None
    units: str | None = None
    limit: float | None = None
    ends: date | None = None
    #: ``monthly`` when ``limit`` is a quota the site refills on the first of each month (Meluxina).
    #: Such a grant still ends on ``ends``; what changes is that ``limit - used`` is this month's
    #: remainder and that running out matters only before the next refill.
    resets: str | None = None
    current: bool = False
    status: str | None = None
    #: Name of the cluster whose allocation (same account) holds the limit this one draws on. Set
    #: instead of ``limit``; ``hpc doctor`` checks that the cluster, the account and its limit exist.
    pool: str | None = None


@dataclass(slots=True)
class ConfigProblem:
    """Something in a cluster file that was read around, for ``hpc doctor`` to report as a warning.

    ``code`` is ``UNKNOWN_KEY`` (a key nothing reads), ``BAD_VALUE`` (an optional value that could not
    be parsed and was left unset), ``DUPLICATE_KEY`` (a key written twice in one mapping) or
    ``NAME_MISMATCH``. A value that cannot be used at all is not one of these: it sets
    ``ClusterConfig.error``.
    """

    code: str
    message: str
    allocation: str | None = None


@dataclass(slots=True)
class ClusterConfig:
    """One server as this tool sees it. ``ignored_keys`` records what the file said and the loader skipped."""

    name: str
    kind: Kind = Kind.SLURM
    scheduler_raw: str | None = None
    ssh: str | None = None
    #: Opt-in: probes share one ssh connection (``ssh.multiplex_options``). Off for every login node
    #: whose policy is unknown; never applied where ``~/.ssh/config`` sets its own ControlPath.
    ssh_multiplex: bool = False
    local: bool = False
    fs_root: str | None = None
    status: str | None = None
    status_note: str | None = None
    #: The remedy to lead an unreachable row with when a probe died on an ssh "Permission denied".
    #: For sites whose auth lapses by design (Vega's OTP-opened ControlMaster, Deucalion's ~10 h
    #: login certificate) that denial is routine, and the raw OpenSSH line reads like a broken key.
    auth_hint: str | None = None
    accounting: str | None = None
    budget_cmd: str | None = None
    budget_probe: str | None = None
    budget_min_interval: float = BUDGET_MIN_INTERVAL_S
    #: Per-cluster overrides of the probe gate defaults above; ``None`` = the default for the kind.
    #: ``probe_*`` cover the queue, the nodes and the cards; ``budget_interval`` the general-pass budget.
    budget_interval: float | None = None
    probe_min_interval: float | None = None
    probe_interval: float | None = None
    node_overview: list[str] | None = None  # None = off, [] = all partitions, [names] = scoped
    default_partition: str | None = None
    internet_login: bool | None = None
    #: Whether compute nodes reach the internet. False is the case that matters: a job on an
    #: air-gapped node cannot pip-install, pull a HF model, or stream to wandb, and the failure
    #: looks like a hang or a stack trace deep in someone else's library.
    internet_compute: bool | None = None
    label: str | None = None
    allocations: dict[str, Allocation] = field(default_factory=dict)
    ignored_keys: list[str] = field(default_factory=list)
    problems: list[ConfigProblem] = field(default_factory=list)
    #: One message per key or value that still holds a placeholder of a template or site recipe
    #: (``PLACEHOLDER_RE``); ``hpc doctor`` reports each as a hard finding.
    placeholders: list[str] = field(default_factory=list)
    source: str | None = None
    error: str | None = None


@dataclass(slots=True)
class AllocationChoice:
    """Result of picking the grant to report on. Never raises — ``hpc`` only ever reads."""

    name: str | None = None
    alloc: Allocation | None = None
    ambiguous: bool = False
    candidates: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- directory resolution
def candidate_dirs() -> list[Path]:
    """The search order, highest precedence first (whether or not the directories exist)."""
    dirs: list[Path] = []
    override = os.environ.get(CONFIG_ENV)
    if override:
        dirs.append(Path(override).expanduser())
    dirs.append(Path.home() / ".config" / "compute" / "clusters")
    return dirs


def config_dir() -> Path | None:
    """The first candidate directory that exists, or ``None`` when nothing is configured yet."""
    for d in candidate_dirs():
        if d.is_dir():
            return d
    return None


# --------------------------------------------------------------------------- parsing
def _as_date(value: object) -> date | None:
    """A date, or ``None``. YAML reads ``2027-01-01 10:00:00`` as a datetime: that is read as its date."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _as_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


#: How ``_shown`` writes a value: a list or mapping to three levels and ten items each, a string from its
#: first 200 characters. A value built from YAML aliases can hold millions of items while the file is
#: small, so only the start of it is looked at.
_REPR = reprlib.Repr()
_REPR.maxlevel = 3
_REPR.maxtuple = _REPR.maxlist = _REPR.maxarray = _REPR.maxdict = 10
_REPR.maxset = _REPR.maxfrozenset = _REPR.maxdeque = 10
_REPR.maxstring = _REPR.maxlong = _REPR.maxother = 200  # set as attributes: Python 3.11 takes no keyword arguments


def _shown(raw: object) -> str:
    """``raw`` as a problem message quotes it: its repr, cut to one line of at most 80 characters."""
    try:
        text = _REPR.repr(raw)
    except (RecursionError, ValueError):  # ValueError: an int with more digits than Python prints
        return f"a {type(raw).__name__} too large to print"
    return text if len(text) <= 80 else text[:77] + "..."


def shown_key(key: object) -> str:
    """A key or file name as a message prints it: as written, or cut like ``_shown`` when it is not text, holds
    a control character or is longer than 80 characters."""
    return key if isinstance(key, str) and len(key) <= 80 and not has_control(key) else _shown(key)


def shown_lines(text: str) -> str:
    """A message of several lines as it is printed, such as a YAML parser's error, which quotes the line at
    fault: every character a terminal would act on, except the line breaks, written as its escape."""
    return "\n".join(
        "".join(ch.encode("unicode_escape").decode("ascii") if has_control(ch) else ch for ch in line)
        for line in text.split("\n")
    )


def _bad_value(problems: list[ConfigProblem], key: str, raw: object, expected: str, allocation: str | None = None) -> None:
    problems.append(ConfigProblem("BAD_VALUE", f"{key}: {_shown(raw)} is not {expected}", allocation))


def _unknown_keys(
    problems: list[ConfigProblem], data: dict, known: frozenset[str], prefix: str = "", allocation: str | None = None
) -> None:
    for key in data:
        if key not in known:
            message = f"{prefix}{shown_key(key)}: unknown key, not read (a typo?)"
            problems.append(ConfigProblem("UNKNOWN_KEY", message, allocation))


def _number(
    problems: list[ConfigProblem], data: dict, key: str, prefix: str = "", allocation: str | None = None
) -> float | None:
    """An optional non-negative number. One that does not parse is reported and read as unset."""
    raw = data.get(key)
    if raw is None:
        return None
    number = _as_float(raw)
    if number is None or number < 0:
        _bad_value(problems, prefix + key, raw, "a number (no unit, not negative); read as unset", allocation)
        return None
    return number


def _mapping(problems: list[ConfigProblem], data: dict, key: str) -> dict:
    raw = data.get(key)
    if raw is not None and not isinstance(raw, dict):
        _bad_value(problems, key, raw, "a mapping; ignored")
    return raw if isinstance(raw, dict) else {}


#: Bidirectional formatting characters: printed, they reorder the text after them. The same set that is
#: removed from a server's output, so a cluster file value and a probe's text follow one rule.
_BIDI_CONTROLS = ssh.BIDI_CONTROLS


def has_control(text: str) -> bool:
    """True when ``text`` carries a character that a terminal acts on instead of printing: a control
    character (Unicode category ``Cc``: ESC, a line break, a tab, ...) or a bidirectional formatting one."""
    return any(unicodedata.category(ch) == "Cc" or ch in _BIDI_CONTROLS for ch in text)


def _printable(problems: list[ConfigProblem], key: str, raw: str | None, allocation: str | None = None) -> str | None:
    """``raw``, or ``None`` when it carries a control character. The views print these values as they
    are, so one with ESC in it would reach the terminal; it is reported and read as unset."""
    if raw is None or not has_control(raw):
        return raw
    _bad_value(problems, key, raw, "text without control characters; read as unset", allocation)
    return None


def _text(
    problems: list[ConfigProblem],
    data: dict,
    key: str,
    prefix: str = "",
    allocation: str | None = None,
    *,
    printed: bool = True,
) -> str | None:
    """An optional string. A value of any other type (a number, a list, a date) is reported and read as unset,
    and so is a ``printed`` value that carries a control character (``has_control``)."""
    raw = data.get(key)
    if raw is None or isinstance(raw, str):
        return _printable(problems, prefix + key, raw, allocation) if printed else raw
    _bad_value(problems, prefix + key, raw, "a string (put it in quotes); read as unset", allocation)
    return None


def _boolean(
    problems: list[ConfigProblem],
    data: dict,
    key: str,
    unset: bool | None,
    prefix: str = "",
    allocation: str | None = None,
) -> bool | None:
    """An optional ``true`` or ``false``. Only a YAML boolean counts: the quoted ``"false"`` is a string,
    and any string is truthy, so anything else is reported and read as ``unset``."""
    raw = data.get(key)
    if raw is None:
        return unset
    if isinstance(raw, bool):
        return raw
    shown = "unknown" if unset is None else str(unset).lower()
    _bad_value(problems, prefix + key, raw, f"true or false (without quotes); read as {shown}", allocation)
    return unset


def _status(
    problems: list[ConfigProblem], data: dict, known: frozenset[str], prefix: str = "", allocation: str | None = None
) -> str | None:
    """An optional ``status:``. A value this tool does not act on (a misspelling) is reported and read as unset."""
    raw = _text(problems, data, "status", prefix, allocation)
    if raw is None or raw in known:
        return raw
    _bad_value(problems, prefix + "status", raw, f"a known status ({', '.join(sorted(known))}); read as unset", allocation)
    return None


def _account(problems: list[ConfigProblem], data: dict, prefix: str, allocation: str) -> str | None:
    """An allocation's account name, always as text. YAML reads an unquoted ``12345`` as a number: it
    is taken as that number's digits and reported, because those are not always what was written
    (``0123`` is octal 83). Anything else that is not a string is reported and read as unset."""
    raw = data.get("account")
    if raw is None or isinstance(raw, str):
        return _printable(problems, prefix + "account", raw, allocation)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        _bad_value(problems, prefix + "account", raw, "an account name; read as unset", allocation)
        return None
    _bad_value(problems, prefix + "account", raw, f"a string — quote it; read as {_shown(str(raw))}", allocation)
    return str(raw)


def _parse_allocation(raw: object, name: str, problems: list[ConfigProblem]) -> Allocation:
    prefix = f"allocations.{name}."
    if not isinstance(raw, dict):
        _bad_value(problems, prefix.rstrip("."), raw, "a mapping; read as empty", name)
    data = raw if isinstance(raw, dict) else {}
    _unknown_keys(problems, data, ALLOCATION_KEYS, prefix, name)
    ends = _as_date(data.get("ends")) if data.get("ends") is not None else None
    if ends is None and data.get("ends") is not None:
        _bad_value(problems, prefix + "ends", data.get("ends"), "a date (YYYY-MM-DD); expiry is not checked", name)
    resets = data.get("resets")
    if resets is not None and resets not in RESETS:
        _bad_value(problems, prefix + "resets", resets, "`monthly`; read as a limit that never refills", name)
        resets = None
    pool = data.get("pool")
    if pool is not None and not isinstance(pool, str):
        _bad_value(problems, prefix + "pool", pool, "a cluster name; read as unset", name)
        pool = None
    pool = _printable(problems, prefix + "pool", pool, name)
    return Allocation(
        account=_account(problems, data, prefix, name),
        fs_root=_text(problems, data, "fs_root", prefix, name),
        units=_text(problems, data, "units", prefix, name),
        limit=_number(problems, data, "limit", prefix, name),
        ends=ends,
        resets=resets,
        current=bool(_boolean(problems, data, "current", False, prefix, name)),
        status=_status(problems, data, DEAD_STATUS, prefix, name),
        pool=pool,
    )


def _parse_allocations(raw: dict, problems: list[ConfigProblem]) -> dict[str, Allocation]:
    """The entries under ``allocations:`` by name. A name is printed as the grant's name, so one with a
    control character is reported and its entry is not read."""
    out: dict[str, Allocation] = {}
    for key, value in raw.items():
        name = str(key)
        if has_control(name):
            _bad_value(problems, "allocations", name, "an allocation name without control characters; not read")
            continue
        out[name] = _parse_allocation(value, name, problems)
    return out


def _parse_node_overview(raw: object, problems: list[ConfigProblem]) -> list[object] | None:
    """The partitions of ``node_overview:`` as written, each checked later by ``_unusable``."""
    if raw is None or raw is False:
        return None
    if raw is True:
        return []  # every partition
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list):
        return list(raw)
    _bad_value(problems, "node_overview", raw, "true, a partition name or a list of them; the per-node table is off")
    return None


def _names(raw: object) -> list[object]:
    """The partition names in ``partitions:`` (a key only the job-submission skill reads) as written: a list,
    one name, or a mapping by name."""
    if raw is None or isinstance(raw, bool):
        return []
    return list(raw) if isinstance(raw, (list, dict)) else [raw]


def _scalar_text(value: object) -> str | None:
    """A name YAML read as a number or a boolean, as its text (``12``, ``True``); ``None`` for a list or a
    mapping, which is never a name. Turning one of those into text would walk all of it."""
    return None if isinstance(value, (list, dict, set)) else str(value)


def _unusable(alias: str | None, partitions: dict[str, list[object]]) -> str | None:
    """Why a value that would reach the ssh argv or a remote shell cannot be used, or ``None``."""
    if alias is not None and not SSH_ALIAS_RE.fullmatch(alias):
        return f"ssh: {_shown(alias)} is not a usable ssh alias (letters, digits and . _ @ - only, not starting with '-')"
    for key, names in partitions.items():
        for raw in names:
            name = _scalar_text(raw)
            if name is None or not PARTITION_RE.fullmatch(name):
                return (
                    f"{key}: {_shown(raw)} is not a partition name (letters, digits and . _ + - only, not starting with '-')"
                )
    return None


#: The values a user replaces before a file is used: the ``YOUR-...`` tokens of the site recipes, and the
#: ``<...>`` ones of the templates that ``hpc example slurm`` and ``hpc example box`` print and of the stubs
#: ``hpc add`` writes. The bracketed ones are listed by name, because a budget probe may hold ``<`` and
#: ``>`` as shell redirections (``cmd <in >out``), awk comparisons (``$2<limit``) or the tags of a web page
#: it reads (``<td>``).
TEMPLATE_PLACEHOLDERS = (
    "name", "ssh-alias", "alias", "something", "short human name", "grant-name", "other-grant", "GRANT",
    "slurm-account", "cluster", "partition", "site-quota-tool", "account-row-pattern", "account-row",
)  # fmt: skip
PLACEHOLDER_RE = re.compile(
    r"(?<![\w-])YOUR-[A-Z0-9]+(?:-[A-Z0-9]+)*|<(?:" + "|".join(map(re.escape, TEMPLATE_PLACEHOLDERS)) + r")>"
)


def _placeholder_message(path: str, text: str, what: str) -> str | None:
    found = list(dict.fromkeys(PLACEHOLDER_RE.findall(text)))
    if not found:
        return None
    shown = ", ".join(shown_key(token) for token in found[:3]) + (", ..." if len(found) > 3 else "")
    if len(found) == 1:
        return f"{path}: {what} the placeholder {shown} — replace it with your own value"
    return f"{path}: {what} the placeholders {shown} — replace them with your own values"


def _placeholders(data: dict) -> list[str]:
    """One message per key or value of the file, at any depth, that still holds a placeholder
    (``PLACEHOLDER_RE``). Each list, mapping and string is looked at once, however many aliases point at it."""
    messages: list[str] = []
    seen: set[int] = set()
    stack: list[tuple[str, object, object]] = [("", None, data)]  # (path, the key it is under, value)
    while stack:
        path, key, value = stack.pop()
        if isinstance(key, str):
            messages.append(_placeholder_message(path, key, "the key itself holds") or "")
        if not isinstance(value, (str, dict, list)) or id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, str):
            messages.append(_placeholder_message(path, value, "holds") or "")
        elif isinstance(value, dict):
            children = [(f"{path}.{shown_key(k)}" if path else shown_key(k), k, item) for k, item in value.items()]
            stack.extend(reversed(children))
        else:
            stack.extend(reversed([(f"{path}[{index}]", None, item) for index, item in enumerate(value)]))
    return [message for message in messages if message]


def parse_cluster(data: dict, *, stem: str, source: str | None = None) -> ClusterConfig:
    """Turn one parsed YAML document into a ``ClusterConfig``. Never raises on odd values.

    An optional value that does not parse is left unset and recorded in ``problems``, as is a key
    nothing reads. An ssh alias or a partition name outside its alphabet sets ``error`` instead: the
    cluster is then not probed at all, because that value would have gone onto a command line.
    """
    problems: list[ConfigProblem] = []
    placeholders = _placeholders(data)
    declared = data.get("name")
    if declared is not None and not valid_name(declared):
        expected = "a server name (letters, digits and . _ -, starting with a letter or digit); the file name is used"
        _bad_value(problems, "name", declared, expected)
        declared = None
    name = declared or stem
    if declared is not None and name != stem:
        problems.append(ConfigProblem("NAME_MISMATCH", f"name: {_shown(name)} does not match the file name {stem!r}"))
    scheduler_raw = data.get("scheduler")
    kind = Kind.BOX if scheduler_raw == "none" else Kind.SLURM
    local = bool(_boolean(problems, data, "local", False))
    # The ssh alias defaults to the cluster name; a `local: true` box has none.
    alias = _text(problems, data, "ssh", printed=False) or (None if local else name)

    internet = _mapping(problems, data, "internet")
    defaults = _mapping(problems, data, "defaults")
    allocations = _mapping(problems, data, "allocations")
    _unknown_keys(problems, data, KNOWN_KEYS | LAUNCH_ONLY_KEYS)
    _unknown_keys(problems, internet, INTERNET_KEYS, "internet.")
    ignored_keys = sorted(str(k) for k in data if k not in KNOWN_KEYS)

    node_overview = _parse_node_overview(data.get("node_overview"), problems)
    default_partition = defaults.get("partition")
    error = _unusable(
        alias,
        {
            "node_overview": node_overview or [],
            "defaults.partition": [] if default_partition is None else [default_partition],
            "partitions": _names(data.get("partitions")),
        },
    )
    if error is not None:
        # As bare as a file that does not parse: no alias, no command, nothing a probe could use.
        return ClusterConfig(
            name=name, ignored_keys=ignored_keys, problems=problems, placeholders=placeholders, source=source, error=error
        )

    budget_min_interval = _number(problems, data, "budget_min_interval")
    # Kept only for `hpc doctor` to quote: a list or a mapping as the start of its repr.
    scheduler_text = None if scheduler_raw is None else _scalar_text(scheduler_raw)
    if scheduler_raw is not None and scheduler_text is None:
        scheduler_text = _shown(scheduler_raw)
    return ClusterConfig(
        name=name,
        kind=kind,
        scheduler_raw=scheduler_text,
        ssh=alias,
        ssh_multiplex=bool(_boolean(problems, data, "ssh_multiplex", False)),
        local=local,
        fs_root=_text(problems, data, "fs_root"),
        status=_status(problems, data, frozenset(OUT_OF_SERVICE)),
        status_note=_text(problems, data, "status_note"),
        auth_hint=_text(problems, data, "auth_hint"),
        accounting=_text(problems, data, "accounting"),
        # Shell text: run on the login node, never printed, so a line break in it is fine.
        budget_cmd=_text(problems, data, "budget_cmd", printed=False),
        budget_probe=_text(problems, data, "budget_probe", printed=False),
        budget_min_interval=BUDGET_MIN_INTERVAL_S if budget_min_interval is None else budget_min_interval,
        budget_interval=_number(problems, data, "budget_interval"),
        probe_min_interval=_number(problems, data, "probe_min_interval"),
        probe_interval=_number(problems, data, "probe_interval"),
        node_overview=None if node_overview is None else [str(p) for p in node_overview],
        default_partition=None if default_partition is None else str(default_partition),
        internet_login=_boolean(problems, internet, "login", None, "internet."),
        internet_compute=_boolean(problems, internet, "compute", None, "internet."),
        label=_text(problems, data, "label"),
        allocations=_parse_allocations(allocations, problems),
        ignored_keys=ignored_keys,
        problems=problems,
        placeholders=placeholders,
        source=source,
    )


class _Loader(yaml.SafeLoader):
    """``SafeLoader``, except that a date PyYAML cannot build (``2027-13-01``) stays the string that was
    written instead of raising ``ValueError`` out of the load (``_parse_allocation`` then reports it),
    and that a key written twice in one mapping is recorded in ``duplicates`` (YAML keeps the last)."""

    def __init__(self, stream: str):
        super().__init__(stream)
        self.duplicates: list[str] = []

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        # Looked at before the merge keys (`<<: *anchor`) are spliced in: a key that overrides a merged
        # one is written once, and is not a duplicate.
        seen: set[tuple[str, str]] = set()
        for key_node, _value in node.value:
            if isinstance(key_node, yaml.ScalarNode) and key_node.tag != "tag:yaml.org,2002:merge":
                key = (key_node.tag, key_node.value)
                if key in seen:
                    self.duplicates.append(key_node.value)
                seen.add(key)
        return super().construct_mapping(node, deep)


def _timestamp(loader: _Loader, node: yaml.ScalarNode) -> object:
    try:
        return loader.construct_yaml_timestamp(node)
    except ValueError:
        return loader.construct_scalar(node)


_Loader.add_constructor("tag:yaml.org,2002:timestamp", _timestamp)


def _one_owner_per_name(cfgs: list[ClusterConfig]) -> None:
    """Several entries with one name: the file named after it keeps the name (else the first), and each
    other file becomes a load error under its own file name. In place.

    A file renamed that way can collide in turn (``x.yaml`` declaring ``name: good`` becomes ``x``, which
    ``y.yaml`` declares), so this repeats until no name repeats. It ends: file names are unique, and an
    entry that carries its own file name keeps it in every later round."""
    while True:
        by_name: dict[str, list[int]] = {}
        for index, cfg in enumerate(cfgs):
            by_name.setdefault(cfg.name, []).append(index)
        clashes = [indexes for indexes in by_name.values() if len(indexes) > 1]
        if not clashes:
            return
        for indexes in clashes:
            name = cfgs[indexes[0]].name
            owner = next((i for i in indexes if Path(cfgs[i].source or "").stem == name), indexes[0])
            for index in indexes:
                if index != owner:
                    source = Path(cfgs[index].source or name)
                    owner_file = Path(cfgs[owner].source or "").name
                    error = f"name: {_shown(name)} is already used by {owner_file} — change `name:` in {source.name}"
                    cfgs[index] = ClusterConfig(name=source.stem, source=cfgs[index].source, error=error)


def load_clusters(directory: Path | None = None) -> list[ClusterConfig]:
    """Load every ``*.yaml`` in the registry, sorted by name. Files starting with ``_`` are skipped.

    A file that fails to parse comes back as a ``ClusterConfig`` carrying ``error`` rather than
    raising: one broken file must not hide the other servers, and ``hpc doctor`` reports
    it as a finding. The same goes for a file whose ``name`` another file already declares.
    """
    directory = directory or config_dir()
    if directory is None or not directory.is_dir():
        return []
    out: list[ClusterConfig] = []
    for path in sorted(directory.glob("*.yaml")):
        if not valid_name(path.stem):  # `_notes.yaml` is skipped on purpose; `hpc doctor` reports any other
            continue
        try:
            loader = _Loader(path.read_text())
            try:
                data = loader.get_single_data() or {}
            finally:
                loader.dispose()
        except (OSError, ValueError, yaml.YAMLError) as exc:  # ValueError: a constructor, or bytes that are not UTF-8
            out.append(ClusterConfig(name=path.stem, source=str(path), error=shown_lines(str(exc))))
            continue
        except RecursionError:
            out.append(ClusterConfig(name=path.stem, source=str(path), error="nested too deeply to read"))
            continue
        if not isinstance(data, dict):
            out.append(ClusterConfig(name=path.stem, source=str(path), error="top level is not a mapping"))
            continue
        duplicates = [
            ConfigProblem(
                "DUPLICATE_KEY", f"{shown_key(key)}: written more than once in one mapping; only the last one is read"
            )
            for key in loader.duplicates
        ]
        try:
            cfg = parse_cluster(data, stem=path.stem, source=str(path))
        except Exception as exc:  # noqa: BLE001 — a value nobody foresaw must cost one row, not the registry
            cfg = ClusterConfig(name=path.stem, source=str(path), error=f"could not be read — {_shown(exc)}")
        cfg.problems[:0] = duplicates
        out.append(cfg)
    _one_owner_per_name(out)
    # ssh.run is handed an alias and nothing else, so the opt-in is declared here, once per load.
    ssh.set_multiplex(c.ssh for c in out if c.ssh_multiplex and c.ssh and not c.error)
    return sorted(out, key=lambda c: c.name)


# --------------------------------------------------------------------------- grant logic
def allocation_state(alloc: Allocation, today: date | None = None) -> str:
    """``active`` | ``expiring`` | ``expired`` | ``unknown``.

    ``unknown`` means the grant declares no end date, which is right while none is confirmed (some
    grant letters give no date). Guessing a date would either silence the 30-day warning or invent
    a false "grant ENDED" alert.
    A grant is ``expiring`` with EXPIRY_WARN_DAYS (30) days left or fewer.
    """
    if alloc.status in DEAD_STATUS:
        return "expired"
    if alloc.ends is None:
        return "unknown"
    left = (alloc.ends - (today or date.today())).days
    if left < 0:
        return "expired"
    if left <= EXPIRY_WARN_DAYS:
        return "expiring"
    return "active"


def days_left(alloc: Allocation, today: date | None = None) -> int | None:
    """Days until the grant ends, or ``None`` when it declares no end date."""
    if alloc.ends is None:
        return None
    return (alloc.ends - (today or date.today())).days


def select_allocation(cfg: ClusterConfig, today: date | None = None) -> AllocationChoice:
    """Pick the grant to report on: the one flagged ``current``, else the only plausible one.

    Ambiguity is reported, never guessed: with several grants marked ``current`` (or several live
    ones and none marked) the right account cannot be derived, and picking wrong would
    silently show the wrong budget.
    """
    allocs = cfg.allocations
    if not allocs:
        return AllocationChoice()

    current = [(n, a) for n, a in allocs.items() if a.current]
    if len(current) > 1:
        return AllocationChoice(ambiguous=True, candidates=[n for n, _ in current])
    if len(current) == 1:
        return AllocationChoice(name=current[0][0], alloc=current[0][1])

    if len(allocs) == 1:
        only = next(iter(allocs.items()))
        return AllocationChoice(name=only[0], alloc=only[1])

    live = [(n, a) for n, a in allocs.items() if allocation_state(a, today) != "expired"]
    if len(live) == 1:
        return AllocationChoice(name=live[0][0], alloc=live[0][1])
    if not live:
        return AllocationChoice()
    return AllocationChoice(ambiguous=True, candidates=[n for n, _ in live])


def select_allocations(cfg: ClusterConfig) -> list[tuple[str, Allocation]]:
    """Every grant the budget view reports on: all allocations, YAML order, minus dead ones.

    Not filtered to the ``current`` one: a multi-grant cluster's remaining compute
    is the sum over its grants, so each gets its own budget row. Date-expired grants stay in
    (they render ENDED and alert) until removed from the YAML; only an explicit dead ``status:``
    marker (one of DEAD_STATUS) drops one from the view.
    """
    return [(n, a) for n, a in cfg.allocations.items() if a.status not in DEAD_STATUS]


@lru_cache(maxsize=1)
def local_hostnames() -> frozenset[str]:
    """Lowercased names this machine answers to: the full hostname and its short first label."""
    try:
        full = socket.gethostname().lower()
    except OSError:
        return frozenset()
    return frozenset(n for n in (full, full.split(".")[0]) if n)


def is_local(cfg: ClusterConfig) -> bool:
    """True when probing this cluster must not ssh: ``local: true``, or this machine is the cluster.

    ``hpc`` usually runs on a laptop or workstation, but it may also run on an interactive GPU box in
    the registry — there the row for the box the tool runs on would otherwise ssh into its own host
    with keys only the laptop holds, and report its own machine as unreachable. Matching the hostname against
    the cluster name and ssh alias routes that one row through a plain local shell instead; every
    other row still goes over ssh.
    """
    if cfg.local:
        return True
    candidates = {cfg.name.lower()}
    if cfg.ssh:
        # An alias may be `user@host` or fully qualified; compare by the bare short host name.
        candidates.add(cfg.ssh.lower().rsplit("@", 1)[-1].split(".")[0])
    return not candidates.isdisjoint(local_hostnames())


def ssh_alias(cfg: ClusterConfig) -> str | None:
    """Where to run a probe: an ssh alias, or ``None`` for "this machine" (see ``is_local``)."""
    return None if is_local(cfg) else cfg.ssh


def is_disabled(cfg: ClusterConfig) -> bool:
    """True when the file marks the server out of service (``status:``), so it is not probed."""
    return cfg.status in OUT_OF_SERVICE


def server_row(cfg: ClusterConfig) -> ServerSnapshot:
    """A snapshot row holding what the config alone says about a server — its name and kind, where it
    is reached, how it is labeled — and no data. The collector's row, the cache's placeholder and the
    watch's first screen all start as this one, so a field set here is in every one of them."""
    return ServerSnapshot(
        name=cfg.name,
        kind=cfg.kind,
        label=cfg.label,
        ssh=ssh_alias(cfg),
        local=is_local(cfg),
        accounting=cfg.accounting,
        node_partitions=cfg.node_overview,
        status=cfg.status,
        status_note=cfg.status_note,
    )


# --------------------------------------------------------------------------- `hpc example`
EXAMPLE_SLURM = """\
# SLURM cluster template — save as ~/.config/compute/clusters/<name>.yaml.
# Only `ssh` and `scheduler` are needed to get a working (sparse) row; everything else adds detail.
# `hpc doctor` validates this file offline and names the exact key at fault.
name: <name>                  # must match the filename
scheduler: slurm              # slurm | none  ("none" = a workstation, see `hpc example box`)
ssh: <ssh-alias>              # ~/.ssh/config alias; `ssh <alias> true` must work. Defaults to `name`.
# local: true                 # only for the machine you run `hpc` on (no ssh hop). Then omit `ssh`.

# Optional: the absolute path of the project filesystem, listed by `hpc doctor`; no view reads it.
# Never use "~" on a SLURM cluster: SLURM does not expand it in #SBATCH --output, so logs land in a
# literal "~" directory.
fs_root: /projects/<something>

label: "<short human name>"   # optional; shown beside the name above the detail tables of `hpc watch`
accounting: "how time is billed here, e.g. 1 node-h = a whole 4x A100 node regardless of --gres"

# Grants on this cluster. Optional — without them there are no budget or expiry checks.
# The budget view reports every allocation listed here (one row per grant, plus a summed total).
# At most one may be `current: true`: the default account to submit with, not a budget filter.
allocations:
  <grant-name>:
    account: <slurm-account>  # allowed characters: A-Z a-z 0-9 . _ @ : -
    fs_root: /projects/<GRANT>
    units: node-h
    limit: 1000
    ends: 2027-07-31          # omit while the end date is not confirmed:
    current: true             # a guessed date either hides the 30-day warning or invents an alert.
    # resets: monthly         # only when `limit` is a quota the site refills every month
  <other-grant>:
    account: <slurm-account>
    units: node-h
    limit: 1000
    # pool: <cluster>   # instead of `limit`: no limit of its own, draws on that cluster's allocation
                        # with the same account (which must have a `limit`); shows used only.

# Human-readable budget command — the fallback when no `budget_probe` is written: its last numeric
# line becomes the budget cell.
budget_cmd: "COLUMNS=200 <site-quota-tool>"

# Machine-readable form of the same thing, so one table can be rendered across every site.
# The contract: it runs over ssh exactly as written, once per cluster (a rate-limited site tool is
# asked once however many grants there are), and prints one line per account on stdout:
#     account=<name> used=<number> [limit=<number>] [unit=<string>]   (quota-metered sites)
#     account=<name> fairshare=<0..1>                                 (no quota; priority scheduling)
#     account=* used=0 [unit=<string>]                                (sentinel, see below)
# Lines are joined to the `allocations:` above by exact account match; a line's limit=/unit= beat
# the YAML values, otherwise the YAML fills them in. An account in the output that the YAML does not
# list gets no row and raises a warning that names it. A listed account with no line renders as an
# error — unless the probe also prints the `account=*` sentinel, which declares "absent from the
# output means zero usage" (for site tools that omit rows for unused accounts). If the tool needs
# the account as an argument, write it literally — this file already names it. The line's exit
# status counts: non-zero fails the budget for that run, whatever was printed, and the last good
# reading is kept — so end the line with a command that succeeds whenever its output is usable
# (the `awk` below does). stderr is discarded.
budget_probe: >-
  <site-quota-tool> 2>/dev/null | awk '/^<account-row-pattern>/
  {printf "account=%s used=%s limit=%s unit=node-h\\n", $1, $2, $3}'

budget_min_interval: 20       # seconds; reuse the cached budget if fresher (rate-limited site tools)

# How often this server may be asked, in seconds. Omit to keep the defaults: queue and nodes at most
# every 30 s whatever the command (60 s for a bare `hpc` or the timer), the budget every 780 s unless
# `hpc budget` asks for it by name. A workstation defaults to 10 s.
# probe_min_interval: 30
# probe_interval: 60
# budget_interval: 780

# Share one ssh connection between probes (ControlMaster=auto, a private ControlPath, ControlPersist=120),
# so an `hpc watch` tick does not log in again. Off by default: a persisted master is a standing session
# on the login node, so enable it only where the site's policy allows that. Ignored for a host whose
# ~/.ssh/config already sets a ControlPath — that master is used as it is.
# ssh_multiplex: true

# Per-node occupancy table (opt-in). A list scopes the sinfo query to those partitions; `true` means
# all of them. Enable for a small cluster you co-own — "is the hardware idle" is actionable.
# Leave off for national systems: thousands of other people's nodes you cannot act on.
# node_overview: [<partition>]

internet:
  login: true                 # can the login node reach the internet?
  compute: false              # and the compute nodes at job runtime? `false` is air-gapped, and
                              # `hpc doctor` says so — a job there cannot install, download a
                              # model, or stream to wandb. Both are shown in the inventory.

# status: access_expired      # mark a server that cannot be reached at all: it is not probed, its
# status_note: "key lapsed"   # STATUS reads `config`, and this note is shown in place of its data.

# On a site whose auth lapses by design (an OTP-opened ControlMaster, a ~10 h login certificate),
# a probe that dies on ssh's "Permission denied" is routine — and the raw denial reads like a broken
# key. This remedy then leads the unreachable row; the denial stays behind it for debugging.
# auth_hint: "2FA lapsed — run `ssh <alias>` (OTP)"

# Keys only the job-submission skill reads (defaults.gres, partitions, cuda_module, umask, ...) are ignored
# here, not an error: `hpc doctor` lists them once per cluster.
"""

EXAMPLE_BOX = """\
# Workstation template (no scheduler) — save as ~/.config/compute/clusters/<name>.yaml.
# `scheduler: none` is what makes this a workstation: nvidia-smi instead of squeue, disk headroom
# instead of a budget command.
name: <name>
scheduler: none
ssh: <ssh-alias>              # ~/.ssh/config alias; `ssh <alias> true` must work. Defaults to `name`.
# local: true                 # only for the machine you run `hpc` on. Do not set it for a remote
                              # workstation — it would probe this machine instead.

fs_root: "~"                  # a tilde is fine on a workstation: nothing writes #SBATCH directives.

label: "<short human name>"
accounting: "no grant — the limit is disk headroom and whoever is already on the GPUs."

internet: {login: true, compute: true}

# No `allocations:` and no `budget_probe:` on a workstation — free disk in $HOME is the budget.
"""

#: The two generic templates. Site recipes are not in here: they are files, read on demand below.
EXAMPLES = {"slurm": EXAMPLE_SLURM, "box": EXAMPLE_BOX}

#: Site recipes: a working file per public computing center, shipped as package data in
#: ``compute/sites/<site>.yaml``. The generic templates explain every key; what a new user at a known
#: center cannot guess is the site's own part — above all the one-line ``budget_probe`` against that
#: center's quota tool — so those files carry it, with the user's own values left as placeholders.
SITES_PACKAGE_DIR = "sites"


def _sites() -> dict[str, Traversable]:
    """Every shipped site recipe by name. Read through ``importlib.resources`` so that it works from an
    installed wheel (or a zip) as well as from a source checkout."""
    directory = resources.files(__package__).joinpath(SITES_PACKAGE_DIR)
    if not directory.is_dir():
        return {}
    return {
        entry.name.removesuffix(".yaml"): entry
        for entry in directory.iterdir()
        if entry.is_file() and entry.name.endswith(".yaml")
    }


def example_names() -> list[str]:
    """What ``hpc example`` accepts: the generic templates first (as a new user reads them), then the
    sites in alphabetical order."""
    return [*EXAMPLES, *sorted(_sites())]


def example_text(name: str) -> str | None:
    """The template or site recipe called ``name``, exactly as shipped, or ``None`` for an unknown name."""
    if name in EXAMPLES:
        return EXAMPLES[name]
    entry = _sites().get(name)
    return None if entry is None else entry.read_text(encoding="utf-8")


def example_description(name: str) -> str:
    """One line for ``hpc example --list``, taken from the file's first comment line so the description
    cannot drift from the file: ``# vega — IZUM Maribor (EuroHPC), Slovenia. SLURM.`` -> the text after
    the name. A generic template's first line (``# SLURM cluster template — save as ...``) is cut at the
    dash instead."""
    text = example_text(name) or ""
    first = text.splitlines()[0] if text else ""
    line = first.removeprefix("#").strip()
    line = line.removeprefix(f"{name} — ")
    return line.split(" — ", 1)[0].strip()
