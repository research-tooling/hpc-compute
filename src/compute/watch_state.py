"""Non-blocking refresh scheduling for the interactive fleet view.

The controller owns background probe futures, but it never pushes data into the UI.  The UI calls
``tick`` periodically; each call applies completed rows and starts work that is due, without waiting
for a probe.  This keeps a slow or unreachable server from delaying healthy rows or key handling.

When a section is due is not decided here: the controller asks the probe gate (``gate.next_due``)
about the row it holds, and its default probe is ``refresh.probe_one``, which claims through the
cache before it connects. So the watch waits out the same intervals, floors and failure backoff as
every other command, and a section another process has just attempted is not attempted again.
"""

from __future__ import annotations

import copy
import functools
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from threading import Event

from . import cache, collect, config, gate, refresh
from .config import ClusterConfig
from .model import GPUS, JOBS, NODES, FleetSnapshot, Kind, SectionStatus, ServerSnapshot, epoch

Probe = Callable[..., ServerSnapshot]
Persist = Callable[[FleetSnapshot], object]
Clock = Callable[[], float]
WallClock = Callable[[], datetime]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class _RunningProbe:
    future: Future[ServerSnapshot]
    scope: frozenset[str]


@dataclass(slots=True)
class _RunningPersist:
    future: Future[object]
    names: frozenset[str]


class WatchController:
    """Per-server scheduler consumed by :mod:`compute.watch`, starting from the cached rows.

    ``clock`` is monotonic and controls every deadline.  Snapshot timestamps are wall-clock values:
    ``wall`` is read to ask the gate how long a row's stamps still hold a section (that wait is then
    counted on ``clock``), and to stamp an attempt whose probe raised and so brought no stamp of its own.

    ``probe`` defaults to the gated ``refresh.probe_one`` and ``persist`` to ``cache.store``, which
    derives the alerts of each stored row again.  ``interval`` is how often the queue, the nodes and
    the cards are refreshed; the gate raises it to the floor of each server, and the budget keeps
    the gate's own general interval.
    """

    def __init__(
        self,
        configs: Sequence[ClusterConfig],
        *,
        interval: float = 60.0,
        previous: FleetSnapshot | None = None,
        probe: Probe | None = None,
        persist: Persist | None = None,
        clock: Clock = time.monotonic,
        wall: WallClock = _utcnow,
    ) -> None:
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("watch interval must be finite and positive")

        ordered = sorted(configs, key=lambda cfg: (cfg.kind is Kind.BOX, cfg.name))
        self._configs = {cfg.name: cfg for cfg in ordered}
        self._names = tuple(self._configs)
        self._policy = gate.Policy({section: float(interval) for section in (JOBS, NODES, GPUS)})
        self._probe = probe
        self._persist = persist if persist is not None else functools.partial(cache.store, derive=self._rederive)
        self._clock = clock
        self._wall = wall
        self._cancel_event = Event()
        self._executor: ThreadPoolExecutor | None = None
        self._persist_executor: ThreadPoolExecutor | None = None
        self._in_flight: dict[str, _RunningProbe] = {}
        self._persist_in_flight: _RunningPersist | None = None
        self._persist_pending: dict[frozenset[str], dict[str, ServerSnapshot]] = {}
        self._manual: set[str] = set()
        self._failures = {name: 0 for name in self._names}
        self._retry_at = {name: 0.0 for name in self._names}
        self._probe_errors: dict[str, str] = {}
        self._persist_errors: dict[str, str] = {}
        self._shutdown_errors: list[str] = []
        self._paused = False
        self._stopped = False

        # A cache produced by a partial command seeds the display but never narrows the full watch.
        self._scope = frozenset(collect.ALL_SECTIONS)
        cached = {row.name: row for row in previous.servers} if previous is not None else {}
        rows = [
            copy.deepcopy(cached[cfg.name]) if cfg.name in cached else replace(config.server_row(cfg), error=cfg.error)
            for cfg in ordered
        ]
        self._snapshot = FleetSnapshot(
            generated_at=previous.generated_at if previous is not None else None,
            scope=sorted(self._scope),
            servers=rows,
        )

        now = self._clock()
        wall_now = self._wall()
        self._due: dict[str, dict[str, float]] = {}
        for cfg, row in zip(ordered, rows, strict=True):
            self._due[cfg.name] = {
                section: now + self._wait_s(cfg, row, section, wall_now) for section in self._sections_for(cfg)
            }

    def _rederive(self, row: ServerSnapshot) -> ServerSnapshot:
        """``refresh.rederive`` for a row this controller merged or stores: its alerts and severity
        describe the data it now holds, whichever probe each part came from."""
        cfg = self._configs.get(row.name)
        return refresh.rederive(cfg, row) if cfg is not None else row

    def _sections_for(self, cfg: ClusterConfig) -> frozenset[str]:
        return frozenset(gate.applicable(cfg, self._scope))

    def _cadence(self, cfg: ClusterConfig, section: str) -> float:
        """Seconds between two automatic probes of ``section``: the gate's interval under this
        watch's policy, so ``--interval`` below a server's floor is raised to the floor."""
        return gate.interval(cfg, section, self._policy)

    def _wait_s(self, cfg: ClusterConfig, row: ServerSnapshot, section: str, wall_now: datetime) -> float:
        """Seconds the gate still holds ``section`` given the stamps in ``row`` — its interval since
        the last attempt (whoever made it) and the failure backoff. 0 when the row has no stamp."""
        try:
            return max(0.0, gate.next_due(cfg, row, section, self._policy, wall_now) - epoch(wall_now))
        except (AttributeError, TypeError, ValueError):  # a row that is not one: due, and the probe reports it
            return 0.0

    @property
    def snapshot(self) -> FleetSnapshot:
        """The current cache/live view.  Callers treat it as read-only."""
        return self._snapshot

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def refreshing(self) -> bool:
        return bool(self._in_flight or self._manual)

    @property
    def in_flight(self) -> tuple[str, ...]:
        return tuple(name for name in self._names if name in self._in_flight)

    @property
    def next_due(self) -> float | None:
        candidates = [
            max(min(self._due[name].values()), self._retry_at[name])
            for name in self._names
            if name not in self._in_flight and self._due.get(name)
        ]
        if self._manual - self._in_flight.keys():
            candidates.append(self._clock())
        return min(candidates, default=None)

    @property
    def last_error(self) -> dict[str, str]:
        errors = dict(self._probe_errors)
        for name, message in self._persist_errors.items():
            errors[name] = f"{errors[name]}; {message}" if name in errors else message
        return errors

    @property
    def shutdown_errors(self) -> tuple[str, ...]:
        return tuple(self._shutdown_errors)

    def toggle_pause(self) -> bool:
        """Toggle regular scheduling and return the new paused state."""
        if self._stopped:
            return self._paused
        self._paused = not self._paused
        if not self._paused:
            self.tick()
        return self._paused

    def refresh(self) -> None:
        """Request one immediate pass over every server, including while paused.

        It skips this controller's schedule and, in the gate, the failure backoff (the key is
        pressed by someone who has probably just renewed a certificate) — not the hard floors:
        inside one, the gated probe hands back the row in the cache without connecting. Nor does it
        override a local precheck that says a login has lapsed: the key covers the whole fleet, and
        only naming one server on the command line sends a login the precheck expects to fail.
        """
        if self._stopped:
            return
        self._manual.update(self._names)
        self.tick()

    def tick(self) -> list[ServerSnapshot]:
        """Apply ready probes and dispatch due ones without waiting for either operation."""
        if self._stopped:
            return []
        now = self._clock()
        changed: list[ServerSnapshot] = []
        self._poll_persist()

        for name in self._names:
            running = self._in_flight.get(name)
            if running is None or not running.future.done():
                continue
            del self._in_flight[name]
            if running.future.cancelled():
                continue
            try:
                current = running.future.result()
                changed.append(self._apply_result(name, current, running.scope, now))
            except Exception as exc:  # noqa: BLE001 - one bad result must not end the watch session
                self._record_unexpected_failure(name, exc, running.scope, now)
                continue

        for name in self._names:
            if name in self._in_flight:
                continue
            cfg = self._configs[name]
            allowed = self._sections_for(cfg)
            manual = name in self._manual
            due = {section for section in allowed if self._due[name][section] <= now and self._retry_at[name] <= now}
            requested = set(allowed) if manual else due
            if not requested or (self._paused and not manual):
                continue
            self._manual.discard(name)
            self._submit(cfg, frozenset(requested), manual=manual)

        return changed

    def _submit(self, cfg: ClusterConfig, scope: frozenset[str], *, manual: bool) -> None:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=min(collect.MAX_WORKERS, max(1, len(self._configs))),
                thread_name_prefix="compute-watch",
            )
        previous = self._server(cfg.name)
        probe = self._probe
        if probe is None:
            policy = replace(self._policy, force=True, bypass_backoff=True) if manual else self._policy
            probe = functools.partial(refresh.probe_one, policy=policy)
        future = self._executor.submit(
            probe,
            cfg,
            set(scope),
            previous=previous,
            cancel_event=self._cancel_event,
        )
        self._in_flight[cfg.name] = _RunningProbe(future=future, scope=scope)

    def _apply_result(self, name: str, current: ServerSnapshot, scope: frozenset[str], now: float) -> ServerSnapshot:
        previous = self._server(name)
        cfg = self._configs[name]
        # Every section of the server the result has a status for, not only the ones asked: a held
        # server comes back as the cache's row, and a probe's result carries the cache's other sections,
        # which another process may have refreshed since this controller last saw them. Their attempt
        # stamps decide what wins.
        carried = {section for section in self._sections_for(cfg) if section in (current.section_status or {})}
        merged = self._rederive(cache.merge_server(previous, current, set(scope) | carried))
        self._replace_server(merged)
        completed_at = current.probed_at or datetime.now(timezone.utc)
        stamps = [stamp for stamp in (self._snapshot.generated_at, completed_at) if stamp is not None]
        self._snapshot.generated_at = max(stamps, key=epoch)

        partial = FleetSnapshot(generated_at=completed_at, scope=sorted(scope), servers=[current])
        self._queue_persist(partial)

        wall_now = self._wall()
        self._failures[name] = 0
        self._retry_at[name] = 0.0
        for section in scope:
            # The row's own stamps say when the gate next grants the section. That also covers a
            # result that is the cache's row because another process had just asked: the wait then
            # runs from that process's attempt. A row without a stamp waits the plain interval.
            wait_s = self._wait_s(cfg, merged, section, wall_now)
            self._due[name][section] = now + (wait_s if wait_s > 0 else self._cadence(cfg, section))
        # A failed connection holds the whole server, including the sections this probe did not ask.
        hold_s = gate.hold_s(cfg, merged, self._policy, wall_now)
        if hold_s > 0:
            for section, due in self._due[name].items():
                self._due[name][section] = max(due, now + hold_s)

        self._probe_errors.pop(name, None)
        return merged

    def _record_unexpected_failure(self, name: str, exc: Exception, scope: frozenset[str], now: float) -> None:
        message = f"unexpected probe error: {type(exc).__name__}: {exc}"
        self._probe_errors[name] = message
        # A probe that raised left no row for the gate to read, so the retry delay is counted here,
        # in the steps the gate uses for a connection that failed.
        index = min(self._failures[name], len(gate.TRANSPORT_BACKOFF_S) - 1)
        self._failures[name] += 1
        self._retry_at[name] = now + gate.TRANSPORT_BACKOFF_S[index]

        retained = copy.deepcopy(self._server(name))
        statuses = retained.section_status or {}
        attempted_at = self._wall()
        for section in scope:
            was = statuses.get(section)
            statuses[section] = SectionStatus(
                last_attempt_at=attempted_at,
                last_success_at=was.last_success_at if was is not None else None,
                error=message,
                attempt_seq=was.attempt_seq if was is not None else 0,
            )
        retained.section_status = statuses
        self._replace_server(retained)
        self._queue_persist(FleetSnapshot(generated_at=attempted_at, scope=sorted(scope), servers=[retained]))

    def _queue_persist(self, snapshot: FleetSnapshot) -> None:
        """Coalesce bounded pending writes by scope, without broadening section ownership."""
        scope = frozenset(snapshot.scope)
        bucket = self._persist_pending.setdefault(scope, {})
        bucket.update({row.name: row for row in snapshot.servers})
        self._start_persist()

    def _start_persist(self) -> None:
        if self._persist_in_flight is not None or not self._persist_pending or self._stopped:
            return
        scope = next(iter(self._persist_pending))
        rows = self._persist_pending.pop(scope)
        snapshot = FleetSnapshot(
            generated_at=datetime.now(timezone.utc),
            scope=sorted(scope),
            servers=[rows[name] for name in self._names if name in rows],
        )
        if self._persist_executor is None:
            self._persist_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="compute-watch-cache")
        self._persist_in_flight = _RunningPersist(
            future=self._persist_executor.submit(self._persist, snapshot),
            names=frozenset(rows),
        )

    def _poll_persist(self) -> None:
        running = self._persist_in_flight
        if running is None or not running.future.done():
            return
        self._persist_in_flight = None
        if not running.future.cancelled():
            try:
                running.future.result()
            except Exception as exc:  # noqa: BLE001 - cache errors are reported while live data stays visible
                message = f"cache write failed: {type(exc).__name__}: {exc}"
                for name in running.names:
                    self._persist_errors[name] = message
            else:
                for name in running.names:
                    self._persist_errors.pop(name, None)
        self._start_persist()

    def _server(self, name: str) -> ServerSnapshot:
        return next(row for row in self._snapshot.servers if row.name == name)

    def _replace_server(self, row: ServerSnapshot) -> None:
        index = self._names.index(row.name)
        self._snapshot.servers[index] = row

    def stop(self) -> None:
        """Signal running probes and cancel queued work without blocking for thread exit."""
        if self._stopped:
            return
        self._stopped = True
        self._cancel_event.set()
        for running in self._in_flight.values():
            running.future.cancel()
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
        self._persist_pending.clear()
        if self._persist_in_flight is not None:
            self._persist_in_flight.future.cancel()
        if self._persist_executor is not None:
            self._persist_executor.shutdown(wait=False, cancel_futures=True)

    def finish_stop(self, timeout: float = 1.5) -> tuple[str, ...]:
        """Gather cancellation failures after the terminal has been restored, waiting at most ``timeout`` s."""
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("shutdown timeout must be finite and non-negative")
        self.stop()
        # A future ``stop`` cancelled while it was still queued never runs, and the executor's
        # shutdown drops it without the notification ``wait`` counts as done: it is finished already.
        by_future = {running.future: name for name, running in self._in_flight.items() if not running.future.cancelled()}
        writer = self._persist_in_flight
        if writer is not None and not writer.future.cancelled():
            by_future[writer.future] = "cache writer"
        if not by_future:
            return self.shutdown_errors

        done, unfinished = wait(by_future, timeout=timeout)
        errors: list[str] = []
        for future in done:
            name = by_future[future]
            if future.cancelled():
                continue
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001 - shutdown reports a worker bug after UI teardown
                errors.append(f"{name}: shutdown raised {type(exc).__name__}: {exc}")
                continue
            if name == "cache writer":
                continue
            row = result
            messages = [row.error or ""]
            messages.extend(status.error or "" for status in (row.section_status or {}).values())
            survivor = next((message for message in messages if "survived TERM" in message), None)
            if survivor is not None:
                errors.append(f"{name}: {survivor}")
        for future in unfinished:
            errors.append(f"{by_future[future]}: cancellation did not finish within {timeout:g}s")

        for error in errors:
            if error not in self._shutdown_errors:
                self._shutdown_errors.append(error)
        return self.shutdown_errors
