"""The probe gate: which sections of which server may be asked right now.

Login nodes must not be polled too often. The gate is the one place that limit is computed, for
every caller: it reads when each section was last attempted (``section_status.last_attempt_at`` in
the on-disk row — a failed attempt counts, because a failed login is still a login) and grants a
section only once that is far enough in the past.

Two numbers per section, both in ``config`` and overridable per cluster:

* the **hard floor** — nothing gets under it, ``force`` included;
* the **general interval** — what a pass that asked for nothing in particular waits (bare ``hpc``,
  the timer, ``serve --refresh``).

A ``Policy`` says which of the two applies: ``general()`` uses the intervals, ``explicit(sections)``
drops the named sections to their floor (``hpc budget`` wants the budget now, not in 13 minutes),
and ``max_age(n)`` asks for "n seconds or the floor, whichever is longer". ``--cached`` does not
come here at all: it reads the cache file and probes nothing.

On top of both sits the **failure backoff**, read from the row's ``link``: a server whose last
connection attempts failed is left alone for longer after each one, and longest when the login was
denied — repeated failed logins are what a login node's ban rule counts. It lives in the cache, so
the timer, ``serve`` and ``watch`` all wait out the same hold. Only a policy with
``bypass_backoff`` skips it (one server named on the command line, the refresh key in ``watch``:
the user has probably just renewed the certificate), and that policy still waits the floor.

Before any of this, a site whose login lapses by design is held while the local precheck says its
login cannot work (``lapsed``). Only a policy with ``override_lapsed`` sends a login anyway: one
server named on the command line, where a person can see the answer. A fleet-wide pass, the
refresh key in ``watch`` included, never does.

Pure: no I/O and no clock of its own. ``cache.claim`` runs ``decide`` under the cache lock and
records what was granted before any ssh, which is what makes two overlapping runs probe once.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime

from . import config
from .config import ClusterConfig
from .model import (
    ALL_SECTIONS,
    BUDGET,
    FAIL_AUTH,
    FAIL_TIMEOUT,
    FAIL_TRANSPORT,
    GPUS,
    JOBS,
    Kind,
    SectionStatus,
    ServerSnapshot,
    applicable_sections,
    epoch,
)
from .probes.ssh import AUTH_LAPSED, AUTH_VALID  # the local precheck's answers; ``refresh`` runs it, the gate does not

#: Seconds a server is left alone after its 1st, 2nd, 3rd... consecutive failed connection; the last
#: entry repeats. A denied login waits long (at most 24 a day per site from the third on); a
#: connection that was refused or timed out is cheap to the site and is retried within minutes.
AUTH_BACKOFF_S = (900.0, 1800.0, 3600.0)
TRANSPORT_BACKOFF_S = (60.0, 120.0, 240.0, 300.0)

#: Seconds a server held for lapsed authentication waits before it is looked at again. Looking costs
#: the site nothing — it is the local precheck that is repeated, not a login.
AUTH_RECHECK_S = 60.0
#: ``valid`` releases an auth hold while the hold stands at this many denials. After a second one the
#: precheck has been wrong about this server (a socket whose master died, a certificate the site no
#: longer accepts), and letting it release the hold again would send a login every interval. A hold
#: of any length is also released by a socket or certificate written after the last denial
#: (``auth_since``): the site has not refused that one, and it can be refused only once, because the
#: denial that follows is then the later of the two.
AUTH_RELEASE_MAX_FAILURES = 1


@dataclass(frozen=True, slots=True)
class Policy:
    """How long a caller is willing to reuse. ``interval`` holds seconds per section; a section it
    does not name waits the general interval. ``force`` drops every section to its floor.
    ``bypass_backoff`` ignores the failure backoff. ``override_lapsed`` probes a server the local
    precheck says cannot log in. No flag gets under a floor."""

    interval: dict[str, float] = field(default_factory=dict)
    force: bool = False
    bypass_backoff: bool = False
    override_lapsed: bool = False

    @classmethod
    def general(cls) -> Policy:
        return cls()

    @classmethod
    def explicit(cls, sections: Iterable[str]) -> Policy:
        """The caller asked for these sections by name: the floor applies to them, not the interval."""
        return cls({section: 0.0 for section in sections})

    @classmethod
    def max_age(cls, seconds: float) -> Policy:
        """``--max-age N``. The floor still holds, so ``--max-age 0`` means "as fresh as it allows"."""
        return cls({section: max(0.0, float(seconds)) for section in ALL_SECTIONS})


@dataclass(slots=True)
class Decision:
    """``probe``: the sections granted. ``held``: the refused ones, with the seconds until each is due.
    ``seq``: the attempt number of each granted section, filled in by ``cache.claim``. ``lapsed``:
    everything is held because the local precheck says a login cannot work; the row should say so."""

    probe: set[str] = field(default_factory=set)
    held: dict[str, float] = field(default_factory=dict)
    seq: dict[str, int] = field(default_factory=dict)
    lapsed: bool = False


def applicable(cfg: ClusterConfig, requested: Iterable[str]) -> set[str]:
    """The requested sections that exist on this server."""
    return set(requested) & applicable_sections(cfg.kind, node_table=cfg.node_overview is not None)


def floor(cfg: ClusterConfig, section: str) -> float:
    """Seconds that must pass between two attempts on ``section``, whoever asks."""
    if section == BUDGET:
        return float(max(0, cfg.budget_min_interval))
    if cfg.probe_min_interval is not None:
        return cfg.probe_min_interval
    return config.BOX_MIN_INTERVAL_S if cfg.kind is Kind.BOX else config.SLURM_MIN_INTERVAL_S


def interval(cfg: ClusterConfig, section: str, policy: Policy) -> float:
    """Seconds ``policy`` waits between two attempts on ``section`` — never less than the floor."""
    low = floor(cfg, section)
    if policy.force:
        return low
    wanted = policy.interval.get(section)
    if wanted is None:
        if section == BUDGET:
            wanted = cfg.budget_interval if cfg.budget_interval is not None else config.BUDGET_INTERVAL_S
        elif cfg.probe_interval is not None:
            wanted = cfg.probe_interval
        else:
            wanted = config.BOX_INTERVAL_S if cfg.kind is Kind.BOX else config.SLURM_INTERVAL_S
    return max(low, wanted)


def is_due(age_s: float, interval_s: float) -> bool:
    """A negative age means the clock stepped back; waiting for it to catch up could take an hour."""
    return age_s < 0 or age_s >= interval_s


def _last_attempt(cfg: ClusterConfig, row: ServerSnapshot | None, section: str) -> float | None:
    """Epoch of the latest attempt on ``section``, or ``None`` when it was never attempted.

    On a box the cards and the processes are one probe pair that fills both ``jobs`` and ``gpus``
    (``cache._BOX_OWNS``), so an attempt on either name is an attempt on both.
    """
    statuses = (row.section_status or {}) if row is not None else {}
    names = (JOBS, GPUS) if cfg.kind is Kind.BOX and section in (JOBS, GPUS) else (section,)
    stamps = [
        epoch(status.last_attempt_at)
        for name in names
        if (status := statuses.get(name)) is not None and status.last_attempt_at is not None
    ]
    return max(stamps) if stamps else None


def backoff_s(cfg: ClusterConfig, link: SectionStatus | None) -> float:
    """Seconds a server is held after the failed connection ``link`` records; 0 when it records none.

    A box that does not answer is not held: it is not a login node, and its 10 s interval is the
    point of it. A denied login is held wherever it happens.
    """
    if link is None or link.failures <= 0:
        return 0.0
    if link.failure_kind == FAIL_AUTH:
        steps = AUTH_BACKOFF_S
    elif link.failure_kind in (FAIL_TRANSPORT, FAIL_TIMEOUT) and cfg.kind is not Kind.BOX:
        steps = TRANSPORT_BACKOFF_S
    else:
        return 0.0
    return steps[min(link.failures, len(steps)) - 1]


def hold_s(cfg: ClusterConfig, row: ServerSnapshot | None, policy: Policy, now: datetime) -> float:
    """Seconds the failure backoff still holds the whole server; 0 when it does not."""
    link = row.link if row is not None else None
    if policy.bypass_backoff or link is None or link.last_attempt_at is None:
        return 0.0
    age_s, hold_s = epoch(now) - epoch(link.last_attempt_at), backoff_s(cfg, link)
    return 0.0 if is_due(age_s, hold_s) else hold_s - age_s


def _wait_s(cfg: ClusterConfig, row: ServerSnapshot | None, section: str, policy: Policy, now: datetime) -> float:
    """Seconds until ``section`` may be probed; 0 when it is due."""
    held_s = hold_s(cfg, row, policy, now)
    last = _last_attempt(cfg, row, section)
    if last is None:
        return held_s  # no row, a legacy row, or a section nobody has asked for yet
    age_s, every_s = epoch(now) - last, interval(cfg, section, policy)
    return held_s if is_due(age_s, every_s) else max(held_s, every_s - age_s)


def next_due(cfg: ClusterConfig, row: ServerSnapshot | None, section: str, policy: Policy, now: datetime) -> float:
    """Epoch second at which ``section`` may next be probed (``now`` when it already may) — for a
    scheduler that wants to sleep until then instead of asking again."""
    return epoch(now) + _wait_s(cfg, row, section, policy, now)


def decide(
    cfg: ClusterConfig,
    row: ServerSnapshot | None,
    requested: Iterable[str],
    now: datetime,
    policy: Policy,
    auth: str | None = None,
    auth_since: float | None = None,
) -> Decision:
    """Split the sections ``requested`` of one server into those to probe now and those to reuse.

    ``auth`` is the local precheck's answer for a site whose authentication lapses by design
    (``auth_hint`` in its config), ``None`` for every other server:

    * ``lapsed`` — nothing is granted, so no login is sent that is known to fail;
    * ``valid`` — a hold left by one denied login is released at once: the certificate was renewed,
      and nobody should have to wait out 15 minutes or know a flag for that. So is a hold left by
      any number of denials when ``auth_since`` (the epoch second the socket or certificate was
      written, ``ssh.local_auth_since``) is later than the last of them;
    * ``unknown`` — the stored backoff applies.

    A policy with ``override_lapsed`` (the user named this server) is probed despite ``lapsed``: the
    precheck reads files and can be wrong, and that one command is the way past it.
    """
    decision = Decision()
    if auth == AUTH_LAPSED and not policy.override_lapsed:
        decision.lapsed = True
        for section in sorted(applicable(cfg, requested)):
            decision.held[section] = max(AUTH_RECHECK_S, _wait_s(cfg, row, section, policy, now))
        return decision
    link = row.link if row is not None else None
    if (
        auth == AUTH_VALID
        and link is not None
        and link.failure_kind == FAIL_AUTH
        and (
            link.failures <= AUTH_RELEASE_MAX_FAILURES
            or (auth_since is not None and link.last_attempt_at is not None and auth_since > epoch(link.last_attempt_at))
        )
    ):
        policy = replace(policy, bypass_backoff=True)
    for section in sorted(applicable(cfg, requested)):
        wait_s = _wait_s(cfg, row, section, policy, now)
        if wait_s <= 0:
            decision.probe.add(section)
        else:
            decision.held[section] = wait_s
    if cfg.kind is Kind.BOX and decision.probe & {JOBS, GPUS}:
        # The pair runs as soon as either name is granted and fills both (the processes give RUN and
        # PEND), so both are granted, requested or not, and both get the stamp of this attempt.
        for section in (JOBS, GPUS):
            decision.held.pop(section, None)
            decision.probe.add(section)
    return decision
