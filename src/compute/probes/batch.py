"""Several probes down one ssh round-trip, and the marker protocol that takes them apart again.

An ssh connection costs ~0.3–1.5 s before a single byte of output appears, and the probes
themselves take milliseconds. Without batching, a SLURM server pays that three times (queue, nodes,
budget) and a GPU workstation three times (cards, processes, disk), one after the other. Batched,
each pays it once: the commands are concatenated, separated by a marker echoed on its own line, and
the reply is split back into the same sections, so the parsers see the same text either way.

Two properties this file exists to guarantee:

* **A broken section cannot take the others down.** Each command reaches the remote shell as one
  quoted word, handed to ``eval`` in its own subshell ``( eval '…' )``, and its exit status is
  written into a completion marker. The shell therefore parses a command only when its section
  runs: a line it cannot parse (a stray ``)``, a trailing ``# note``) fails that section alone, as
  a missing site tool does, while every other section still runs and is still parsed. The caller
  parses each section under its own guard.
* **The marker cannot be forged.** Every marker carries a random per-call nonce
  (``@@COMPUTE:QUEUE:<nonce>@@``) and is matched only as a whole line with that nonce. The queue
  probe prints job names verbatim, and a name can hold a newline, so a user who can submit a job
  can print any line they like, but not one containing a nonce they have never seen. The same nonce
  also ends every squeue row (``slurm.queue_command``), so text inside a job name cannot pass for a
  further row. (The probes' own
  ``@@ME`` / ``@@JOBS`` markers are a different, shorter alphabet; they live inside a section.)
"""

from __future__ import annotations

import re
import secrets
import shlex
from dataclasses import dataclass

def new_nonce() -> str:
    """A fresh random token for one batched call. Every marker of that call carries it, so text that
    the remote commands print (a job name is free text written by any user) cannot forge a marker."""
    return secrets.token_hex(8)


_NONCE_RE = re.compile(r"[0-9a-f]{8,64}")


def _check(nonce: str) -> str:
    if not _NONCE_RE.fullmatch(nonce):
        raise ValueError("nonce must be 8-64 lower-case hex digits (see new_nonce)")
    return nonce


def marker(section: str, nonce: str) -> str:
    """The line that announces ``section`` in a batched reply."""
    return f"@@COMPUTE:{section.upper()}:{_check(nonce)}@@"


def status_marker(section: str, rc: int, nonce: str) -> str:
    """The line that closes ``section`` with its command exit status."""
    return f"@@COMPUTE_RC:{section.upper()}:{_check(nonce)}:{rc}@@"


def section_of(line: str, nonce: str) -> str | None:
    """The section a line announces, or ``None`` — which is what almost every line is.

    Matching is anchored on the whole (stripped) line and on this call's nonce; the module docstring
    says why.
    """
    m = re.fullmatch(rf"@@COMPUTE:([A-Z0-9_]+):{_check(nonce)}@@", line.strip())
    return m.group(1).lower() if m else None


def status_of(line: str, nonce: str) -> tuple[str, int] | None:
    """The section and exit code announced by a completion marker, if this is one."""
    m = re.fullmatch(rf"@@COMPUTE_RC:([A-Z0-9_]+):{_check(nonce)}:([0-9]+)@@", line.strip())
    return (m.group(1).lower(), int(m.group(2))) if m else None


def combine(sections: list[tuple[str, str]], nonce: str) -> str:
    """Combine commands while retaining every section's exit status.

    Each command is single-quoted and run by ``eval`` in its own subshell. The quoting keeps the
    command out of the combined line's own parse, so a syntax error in it is reported by ``eval``
    as that section's non-zero status; the subshell keeps an ``exit`` inside a site-provided budget
    command from aborting later sections. ``eval`` sees exactly the command as written. The wrapper
    does not enable shell error modes: the registered command decides which of its own operations
    are required, and its final status is recorded without rewriting arbitrary site commands.
    ``nonce`` (from ``new_nonce``) is the only part of the command that varies between calls.
    """
    parts: list[str] = []
    for name, command in sections:
        parts.append(f"echo {marker(name, nonce)}")
        upper = name.upper()
        parts.append(
            f"( eval {shlex.quote(command)} ); _compute_rc=$?; "
            f"printf '\\n@@COMPUTE_RC:{upper}:{_check(nonce)}:%s@@\\n' \"$_compute_rc\""
        )
    return "; ".join(parts)


@dataclass(slots=True)
class SectionResult:
    """One framed section. ``rc=None`` means its completion marker never arrived."""

    text: str = ""
    rc: int | None = None

    @property
    def complete(self) -> bool:
        return self.rc is not None

    @property
    def ok(self) -> bool:
        return self.rc == 0


def split_results(out: str, nonce: str) -> dict[str, SectionResult]:
    """Parse section text together with its individually recorded exit status."""
    chunks: dict[str, list[str]] = {}
    statuses: dict[str, int] = {}
    current_name: str | None = None
    for line in out.splitlines():
        name = section_of(line, nonce)
        if name is not None:
            current_name = name
            chunks.setdefault(name, [])
            continue
        status = status_of(line, nonce)
        if status is not None:
            name, rc = status
            if name in chunks:
                if chunks[name] and chunks[name][-1] == "":
                    chunks[name].pop()  # the framing newline before the completion marker
                statuses[name] = rc
            if current_name == name:
                current_name = None
            continue
        if current_name is not None:
            chunks[current_name].append(line)
    return {name: SectionResult("\n".join(lines), statuses.get(name)) for name, lines in chunks.items()}


def split(out: str, nonce: str) -> dict[str, str]:
    """Take a batched reply apart -> ``{section: text}``.

    A section missing from the result is missing from the reply: the remote shell never got that far, so
    the caller can tell "the tool printed nothing" (empty string) from "the reply was truncated"
    (absent key). Anything before the first marker — a login banner, a stray warning — is dropped.
    """
    return {name: result.text for name, result in split_results(out, nonce).items()}
