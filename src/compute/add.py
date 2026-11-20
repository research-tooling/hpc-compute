"""``hpc add NAME [--ssh ALIAS]`` — onboard a server in one command, from a live probe.

(The other way in is ``skillimport.py``: ``hpc add --from-skill PATH`` reads the cluster file of
the job-submission skill, offline. Both write the same shape of file, sharing the emit helpers and
the budget contract below.)

A new server is an ssh alias plus a YAML file, and this module writes the YAML file for the common
cases. One ssh round-trip asks the host what it is — scheduler, ``$HOME``, GPUs, partitions, the
accounts this user is a member of — and the answers are written into a config file that
``hpc doctor`` then validates and a live probe then exercises.

What is not detected: ``budget_probe`` (every center invents its own quota tool),
``limit`` and ``ends`` (they live in a grant letter, not on the machine). Those are written as
commented stubs carrying their contract, because a guessed budget is worse than no budget — it
silences the warning that the grant is nearly spent.

The new file goes into the directory every other command reads. Config resolution takes the first
directory that exists and never merges (``$COMPUTE_CONFIG_DIR`` -> ``~/.config/compute/clusters``),
so a file anywhere else would not add a server; see ``target_dir``.
"""

from __future__ import annotations

import math
import os
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

from . import config
from .probes import batch, ssh

#: One round-trip, one section per question. ``batch.combine`` runs each in its own subshell, so a
#: missing tool costs an empty section, never the whole reply.
PROBES: list[tuple[str, str]] = [
    # `command -v sinfo` decides "is this a cluster or a box".
    ("scheduler", "command -v sinfo >/dev/null 2>&1 && echo slurm || echo box"),
    ("home", "echo $HOME"),
    ("gpus", "nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null"),
    # `%P` is the partition name with a trailing `*` on the cluster default — one field, two answers.
    ("partitions", "sinfo -s -h -o '%P' 2>/dev/null | sort -u"),
    ("accounts", "sacctmgr -nP show assoc user=$USER format=account 2>/dev/null | sort -u"),
    # Not every site lets a user query sacctmgr; sshare answers the same question from the other side.
    ("accounts_alt", "sshare -nP -U -o Account 2>/dev/null | tr -d '| ' | sort -u"),
]


@dataclass(slots=True)
class Detected:
    """What the host said about itself. Every field degrades to a safe default."""

    scheduler: str = "slurm"
    home: str | None = None
    gpus: list[str] = field(default_factory=list)
    partitions: list[str] = field(default_factory=list)
    default_partition: str | None = None
    accounts: list[str] = field(default_factory=list)

    @property
    def is_box(self) -> bool:
        return self.scheduler == "box"


def _lines(text: str) -> list[str]:
    return [ln.strip() for ln in (text or "").splitlines() if ln.strip()]


def parse_detection(chunks: dict[str, str]) -> Detected:
    """Turn the batched reply into ``Detected``. Pure — the unit-testable half of this module."""
    out = Detected()
    scheduler = _lines(chunks.get("scheduler", ""))
    out.scheduler = "box" if (scheduler and scheduler[-1] == "box") else "slurm"

    home = _lines(chunks.get("home", ""))
    out.home = home[0] if home and home[0].startswith("/") else None

    out.gpus = _lines(chunks.get("gpus", ""))

    for raw in _lines(chunks.get("partitions", "")):
        name = raw.removesuffix("*")
        if not config.PARTITION_RE.fullmatch(name):  # the loader would refuse the file that names it
            continue
        if raw.endswith("*") and out.default_partition is None:
            out.default_partition = name
        if name not in out.partitions:
            out.partitions.append(name)
    if out.default_partition is None and out.partitions:
        out.default_partition = out.partitions[0]

    accounts = _lines(chunks.get("accounts", "")) or _lines(chunks.get("accounts_alt", ""))
    out.accounts = [a for a in dict.fromkeys(accounts) if config.valid_account(a)]
    return out


def detect(
    alias: str, *, timeout: float = 25.0, cancel_event: threading.Event | None = None
) -> tuple[Detected | None, ssh.ProbeResult]:
    """Ask the host what it is. ``(None, result)`` when ssh itself failed — then nothing is written.
    Setting ``cancel_event`` stops the ssh call."""
    nonce = batch.new_nonce()
    res = ssh.run(alias, batch.combine(PROBES, nonce), timeout=timeout, cancel_event=cancel_event)
    if not res.ok:
        return None, res
    return parse_detection(batch.split(res.stdout, nonce)), res


# --------------------------------------------------------------------------- YAML generation
def gpu_summary(gpus: list[str]) -> str:
    counts: dict[str, int] = {}
    for g in gpus:
        counts[g] = counts.get(g, 0) + 1
    return ", ".join(f"{n}x {name}" for name, n in counts.items())


#: Column the inline comments start at, so the TODO stubs line up as a readable right-hand margin.
COMMENT_COL = 30


def with_comment(code: str, comment: str) -> str:
    """One generated line: code padded to the comment margin, then its comment. Shared with the
    skill importer so both onboarding paths produce a file with the same shape.

    Code longer than the margin (an imported absolute path) keeps two spaces before its comment.
    """
    return f"{code}{' ' * max(COMMENT_COL - len(code), 2)}{comment}"


def yaml_scalar(text: str, *, quoted: bool = False) -> str:
    """``text`` as a one-line YAML scalar that loads back as exactly that string, as a value or as a
    mapping key. Bare where YAML reads the bare text back unchanged; otherwise double-quoted, with
    YAML's own escapes: ``12345`` is a number, ``no`` a boolean, ``/a #b`` ends at the comment, and a
    line break would start a new key. ``quoted`` asks for the quotes in every case. Shared with the
    skill importer."""
    if not quoted and text.isprintable() and text != "<<":  # `<<:` as a key merges a mapping in
        try:
            if yaml.safe_load(text) == text:
                return text
        except Exception:  # noqa: BLE001 — text YAML cannot read back (`2027-13-01`, `[[[`) is quoted
            pass
    return yaml.safe_dump(text, default_style='"', allow_unicode=True, width=math.inf).rstrip("\n")


def comment_text(value: object) -> str:
    """``value`` for a ``#`` comment in a generated file: its line breaks become spaces, so no part of it
    can start a line of its own and be read as a key, and any other character that is not printable is
    written as its escape (``\\x00``), because YAML refuses some of them even inside a comment."""
    text = " ".join(str(value).splitlines())
    return "".join(ch if ch.isprintable() else ch.encode("unicode_escape").decode("ascii") for ch in text)


def _allocation_block(accounts: list[str]) -> list[str]:
    """One entry per detected account, with the non-detectable grant terms as commented stubs."""
    if not accounts:
        return [
            with_comment("# allocations:", "# TODO: no SLURM account was detected. Add one per grant:"),
            "#   <grant-name>:",
            "#     account: <slurm-account>",
            "#     current: true",
        ]
    single = len(accounts) == 1
    out = ["allocations:"]
    for acct in accounts:
        out.append(f"  {yaml_scalar(acct)}:")
        out.append(f"    account: {yaml_scalar(acct)}")
        if single:
            out.append(with_comment("    current: true", "# the default account to submit with"))
        else:
            out.append(
                with_comment(
                    "    # current: true", "# TODO: mark one account (the default to submit with; budgets report all)"
                )
            )
        out.append(with_comment("    # units: node-h", "# TODO: what this site meters — not detectable over ssh"))
        out.append(with_comment("    # limit: 1000", "# TODO: the grant's ceiling, from the grant letter"))
        out.append(with_comment("    # ends: 2027-07-31", "# TODO: omit while the end date is not confirmed —"))
        out.append(with_comment("    #", "#       never guess one."))
        out.append(with_comment("    # resets: monthly", "# TODO: only when `limit` is refilled every month"))
    return out


#: The half of the budget stub that is the same wherever the file came from: what the one shell line
#: must print. The skill importer prepends its own lead-in (it knows what the skill's cluster file says
#: about quota) and then reuses this verbatim, so the contract is written down in exactly one place.
BUDGET_CONTRACT = [
    "# The contract: it runs over ssh exactly as written, once per cluster, and prints one line per account:",
    "#   account=<name> used=<n> [limit=<n>] [unit=<s>]  (metered)  |  account=<name> fairshare=<0..1>",
    "# Lines join to `allocations:` by exact account match; a line's limit=/unit= beat the YAML values.",
    "# A listed account with no line is an error, unless the probe prints the `account=* used=0`",
    "# sentinel (for tools that omit rows for unused accounts). A needed account argument is written",
    "# literally — the allocations above name it. See `hpc example slurm` for the worked example.",
    '# budget_cmd: "COLUMNS=200 <site-quota-tool>"     # fallback when no probe is written: its last numeric line is shown',
    "# budget_probe: >-",
    "#   <site-quota-tool> 2>/dev/null | awk '/^<account-row>/ {printf \"account=%s used=%s limit=%s\\n\", $1, $2, $3}'",
]

BUDGET_STUB = [
    "# No budget probe is detectable: every center invents its own quota tool. Write one shell line.",
    *BUDGET_CONTRACT,
]


def generate_yaml(name: str, alias: str, det: Detected, *, today: date | None = None) -> str:
    """The config file for a detected server. Deterministic — the golden-file test depends on it."""
    stamp = (today or date.today()).isoformat()
    out = [
        f"# {comment_text(name)} — written by `hpc add` on {stamp} from a live probe of ssh alias `{comment_text(alias)}`.",
        "# Detected values are filled in; everything commented out needs a human (or is simply optional).",
        "# `hpc doctor` validates this file offline and names the exact key at fault.",
        f"name: {yaml_scalar(name)}",
        f"scheduler: {'none' if det.is_box else 'slurm'}",
        f"ssh: {yaml_scalar(alias)}",
        "",
    ]
    if det.is_box:
        tilde = "a tilde is fine on a workstation — nothing writes #SBATCH here"
        out += [
            (
                f"fs_root: {yaml_scalar(det.home)}   # detected: $HOME ({tilde})"
                if det.home
                else f'# fs_root: "~"   # optional; $HOME was not detected ({tilde})'
            ),
            "",
        ]
        gpus = f"# GPUs detected: {comment_text(gpu_summary(det.gpus))}" if det.gpus else "# No nvidia-smi / no GPUs detected."
        out.append(gpus)
        out += [
            '# label: "<short human name>"',
            '# accounting: "no grant — the limit is disk headroom and whoever is already on the GPUs."',
            "# internet: {login: true, compute: true}",
            "",
            "# No `allocations:` and no `budget_probe:` on a workstation — free disk in $HOME is the budget.",
        ]
        return "\n".join(out) + "\n"

    out += [
        "# SLURM does not expand '~' in #SBATCH --output, so this must stay an absolute path.",
        (
            f"fs_root: {yaml_scalar(det.home)}   # detected: $HOME on the login node"
            if det.home
            else "# fs_root: /absolute/path   # optional (your project directory); $HOME was not detected"
        ),
        "",
        *_allocation_block(det.accounts),
        "",
    ]
    if det.partitions:
        out += [
            f"# Partitions detected: {comment_text(', '.join(det.partitions))}",
            "defaults:",
            f"  partition: {yaml_scalar(det.default_partition)}   # fallback scope for `hpc nodes <name>`",
            "",
            "# Per-node occupancy table (opt-in). Enable for a small cluster you co-own — 'is the hardware",
            "# idle' is actionable; on a national system it is thousands of other people's nodes.",
            f"# node_overview: [{yaml_scalar(det.default_partition)}]",
            "",
        ]
    out += [
        *BUDGET_STUB,
        "",
        '# accounting: "how time is billed here, e.g. 1 node-h = a whole 4x A100 node regardless of --gres"',
        "# internet:",
        "#   login: true               # can the login node reach the internet?",
        "#   compute: false            # and the compute nodes at job runtime? `false` is air-gapped,",
        "#                             # and `hpc doctor` then says so.",
    ]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- where to write
class TargetDirError(Exception):
    """There is no directory a new cluster file could go into and be read; the message says what to do."""


def target_dir() -> Path:
    """Where a new cluster file belongs: the directory the other commands read (``config.config_dir``),
    or the first candidate when none exists yet.

    ``$COMPUTE_CONFIG_DIR`` naming a directory that does not exist while another directory is in use
    raises ``TargetDirError``: a file written to the named directory would create it, and from then on
    every command would read only that one file; a file written to the directory in use would ignore
    the variable.
    """
    first, active = config.candidate_dirs()[0], config.config_dir()
    if active is None:
        return first
    if os.environ.get(config.CONFIG_ENV) and active != first:
        raise TargetDirError(
            f"${config.CONFIG_ENV} is {first}, which does not exist, while the cluster files are read from "
            f"{active}. Create {first} to keep this server's file there (it is then the only directory read), "
            f"or unset {config.CONFIG_ENV} to add the server to {active}."
        )
    return active


def write_file(path: Path, text: str) -> None:
    """Write ``text`` as the cluster file ``path``, replacing whatever is there.

    The text goes to a temporary file in the same directory and is moved onto ``path`` with
    ``os.replace``. ``Path.write_text`` follows a symlink at ``path`` and overwrites its target, which
    can be a file outside the config directory; ``os.replace`` replaces the link itself. The file
    ends up mode 0o644 (``mkstemp`` creates 0o600).
    """
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
