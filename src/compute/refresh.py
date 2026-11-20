"""One gated pass over the fleet: claim, probe what was granted, store, and hand back what to show.

Every command that probes goes through here, so "do not poll a login node too often" holds for all
of them by construction rather than by each caller remembering to check:

0. ``ssh.local_auth`` reads this machine's ssh files for the sites whose authentication lapses by
   design: one whose certificate has expired or whose master is gone is not sent a login at all.
1. ``cache.claim`` runs ``gate.decide`` per server under the cache lock and stamps the granted
   sections, before any ssh. A second process arriving a moment later reads those stamps and is
   granted nothing.
2. ``collect.collect`` probes exactly the granted sections of exactly the granted servers.
3. ``cache.store_all`` merges the result in one write — one partial snapshot per distinct scope,
   because the gate grants different sections on different servers.

A server the gate held is not a failure and is not shown as one: its row comes out of the cache as
it is, last success and age included.
"""

from __future__ import annotations

import copy
import dataclasses
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from . import cache, collect, config, gate
from .config import ClusterConfig
from .model import FleetSnapshot, ServerSnapshot
from .probes import ssh

#: Alerts only the run that made a row can raise: its connection failed, part of its reply was
#: unreadable, its config does not load, it is out of service. ``collect.derive_alerts`` raises every
#: other code from the row's own data.
_RUN_ALERTS = frozenset({"unreachable", "probe_error", "config", "disabled"})


@dataclass(slots=True)
class Outcome:
    """What one pass did. ``refresh`` returns only ``snapshot``; the CLI needs the rest."""

    #: What to render, in the order of the configs: this run's row for a server that was probed, the
    #: cache's row for one that was held.
    snapshot: FleetSnapshot
    #: The document on disk after this pass (``None`` only when there is no readable cache).
    cached: FleetSnapshot | None = None
    decisions: dict[str, gate.Decision] = field(default_factory=dict)
    #: Server name -> the sections asked of it. Empty when the gate held everything.
    probed: dict[str, set[str]] = field(default_factory=dict)
    #: The offline guard held the data back: something was probed, nothing answered, and the cache
    #: has rows that did. ``cached`` is then the better picture of the fleet.
    guarded: bool = False
    #: A cache file that could not be written is reported, never a reason to fail.
    warning: str | None = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _local_auth(cfgs: Sequence[ClusterConfig]) -> dict[str, tuple[str, float | None]]:
    """What this machine's ssh files say about a login, for the servers whose authentication lapses by
    design (``auth_hint``): the precheck's answer and, for a ``valid`` one, the epoch second the socket
    or certificate was written. Local commands only, and run before the claim: the cache lock is not
    the place to wait for a subprocess."""
    answers: dict[str, tuple[str, float | None]] = {}
    for cfg in cfgs:
        alias = config.ssh_alias(cfg)
        if cfg.auth_hint and alias and not cfg.error and not config.is_disabled(cfg):
            state = ssh.local_auth(alias)
            answers[cfg.name] = (state, ssh.local_auth_since(alias) if state == ssh.AUTH_VALID else None)
    return answers


def _lapsed_row(cfg: ClusterConfig, was: ServerSnapshot | None) -> ServerSnapshot:
    """``cache.lapsed_row`` with the alerts a probed row would have: the views name an unreachable
    server through its ``unreachable`` alert, and the hint has to be in that line."""
    row = cache.lapsed_row(cfg, copy.deepcopy(was))
    row.alerts = []
    collect.derive_alerts(cfg, row)
    return row


def rederive(cfg: ClusterConfig, row: ServerSnapshot) -> ServerSnapshot:
    """``row`` with alerts and severity that describe its data, for a row a merge put together from
    several runs (the budget of one, the queue of another). The run's own alerts are kept; the rest
    are derived again. A server whose config does not load or that is out of service is returned as
    it is: the collector sets the alerts of such a row itself and derives none."""
    if cfg.error or config.is_disabled(cfg):
        return row
    out = dataclasses.replace(
        row, capacity=dataclasses.replace(row.capacity), alerts=[a for a in row.alerts if a.code in _RUN_ALERTS]
    )
    collect.derive_alerts(cfg, out, probed=False)  # the run's own ``unreachable`` is among those kept
    return out


def _claim(
    cfgs: Sequence[ClusterConfig], sections: set[str], policy: gate.Policy, now: datetime | None
) -> tuple[FleetSnapshot | None, dict[str, gate.Decision], datetime, str | None]:
    """The claim, the instant it was made at (``now`` when given, else read under the cache lock), a warning."""
    auth = _local_auth(cfgs)

    def decide(cfg: ClusterConfig, row: ServerSnapshot | None, stamp: datetime) -> gate.Decision:
        return gate.decide(cfg, row, sections, stamp, policy, *auth.get(cfg.name, (None, None)))

    try:
        previous, decisions, stamp = cache.claim(
            cfgs, sections, decide, now=now, clock=lambda: _utcnow(), on_lapsed=_lapsed_row
        )
    except OSError as exc:  # unwritable state directory, or the lock timed out
        # Still decide from what can be read, so an existing cache keeps limiting the probes; only
        # the claim itself is lost.
        stamp = now or _utcnow()
        previous = cache.load_cache()
        rows = {s.name: s for s in previous.servers} if previous is not None else {}
        decisions = {cfg.name: decide(cfg, rows.get(cfg.name), stamp) for cfg in cfgs}
        return previous, decisions, stamp, f"could not record the probe claim in {cache.cache_path()}: {exc}"
    return previous, decisions, stamp, None


def run(
    cfgs: Sequence[ClusterConfig],
    scope: set[str] | tuple[str, ...] = collect.ALL_SECTIONS,
    *,
    policy: gate.Policy,
    timeout_s: float = collect.DEFAULT_TIMEOUT_S,
    deadline_s: float = collect.DEFAULT_DEADLINE_S,
    batch: bool = True,
    today: date | None = None,
    now: datetime | None = None,
    on_start: Callable[[list[str]], None] | None = None,
    on_result: Callable[[ServerSnapshot], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Outcome:
    """One gated pass, with everything a caller might need to know about it.

    ``on_start``, ``on_result`` and ``cancel_event`` are ``collect.collect``'s: who is being asked, each
    row as it arrives, and the way to stop the pass."""
    sections = set(scope)
    previous, decisions, stamp, warning = _claim(cfgs, sections, policy, now)

    scopes: dict[str, set[str]] = {}
    for cfg in cfgs:
        decision = decisions[cfg.name]
        if decision.probe:
            scopes[cfg.name] = set(decision.probe)
        elif not decision.held:
            # Nothing in scope exists on this server (`hpc gpus cluster-a`). The collector answers that
            # without a round-trip, and its "not probed" row is what the command shows.
            scopes[cfg.name] = set(sections)

    lapsed = [cfg for cfg in cfgs if decisions[cfg.name].lapsed]
    live: FleetSnapshot | None = None
    cached, guarded = previous, False
    if scopes:
        live = collect.collect(
            list(cfgs),
            sections,
            today=today,
            deadline_s=deadline_s,
            timeout_s=timeout_s,
            batch=batch,
            previous=previous,
            scopes=scopes,
            now=stamp,
            seqs={name: decision.seq for name, decision in decisions.items()},
            on_start=on_start,
            on_result=on_result,
            cancel_event=cancel_event,
        )
        groups: dict[frozenset[str], list[ServerSnapshot]] = {}
        for row in live.servers:
            groups.setdefault(frozenset(scopes[row.name]), []).append(row)
        partials = [
            FleetSnapshot(generated_at=live.generated_at, scope=sorted(granted), servers=rows)
            for granted, rows in groups.items()
        ]
        by_name = {cfg.name: cfg for cfg in cfgs}
        try:
            guarded = not cache.store_all(partials, derive=lambda row: rederive(by_name[row.name], row))
        except OSError as exc:
            warning = f"could not write {cache.cache_path()}: {exc}"
        cached = cache.load_cache()
    elif lapsed:
        cached = cache.load_cache() or previous  # the claim wrote the hint rows; `previous` predates them

    shown = {s.name: s for s in cached.servers} if cached is not None else {}
    shown.update({s.name: s for s in live.servers} if live is not None else {})
    for cfg in lapsed:  # also when the claim could not be written: the view still says why nobody asked
        shown[cfg.name] = _lapsed_row(cfg, shown.get(cfg.name))
    # The rows just probed were each worked out alone. Before any is shown, the whole fleet (the cached
    # rows included, also those this command does not show) settles what several sites share.
    collect.settle(shown.values(), now=stamp if live is not None else None)
    snapshot = FleetSnapshot(
        generated_at=stamp if live is not None else (cached.generated_at if cached is not None else None),
        scope=sorted(sections),
        servers=[shown[cfg.name] for cfg in cfgs if cfg.name in shown],
    )
    return Outcome(snapshot=snapshot, cached=cached, decisions=decisions, probed=scopes, guarded=guarded, warning=warning)


def refresh(
    cfgs: Sequence[ClusterConfig],
    scope: set[str] | tuple[str, ...] = collect.ALL_SECTIONS,
    *,
    policy: gate.Policy,
    timeout_s: float = collect.DEFAULT_TIMEOUT_S,
    deadline_s: float = collect.DEFAULT_DEADLINE_S,
    batch: bool = True,
    today: date | None = None,
    now: datetime | None = None,
) -> FleetSnapshot:
    """Bring the cache up to date as far as the gate allows and return the fleet to render."""
    outcome = run(cfgs, scope, policy=policy, timeout_s=timeout_s, deadline_s=deadline_s, batch=batch, today=today, now=now)
    return outcome.snapshot


def probe_one(
    cfg: ClusterConfig,
    scope: set[str],
    *,
    previous: ServerSnapshot | None = None,
    cancel_event: threading.Event | None = None,
    policy: gate.Policy | None = None,
) -> ServerSnapshot:
    """The gated form of ``collect.collect_one``, with the signature ``watch_state.Probe`` expects.

    It claims and probes but does not store: the watch controller persists its own results. A held
    server comes back as the row in the cache, which is also how a scheduler that keeps its own copy
    gets to see what another process probed in the meantime.
    """
    disk, decisions, stamp, _warning = _claim([cfg], set(scope), policy or gate.Policy.general(), None)
    row = next((s for s in disk.servers if s.name == cfg.name), None) if disk is not None else None
    if decisions[cfg.name].lapsed:
        return _lapsed_row(cfg, row or previous)
    granted = decisions[cfg.name].probe
    if not granted and row is not None:
        return copy.deepcopy(row)
    return collect.collect_one(
        cfg,
        set(granted),
        previous=row or previous,
        cancel_event=cancel_event,
        now=stamp,
        attempt_seq=decisions[cfg.name].seq,
    )
