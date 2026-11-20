"""``--json``: the snapshot as a document.

There is no separate JSON shape to keep in step with the terminal one — this dumps what
``model.to_json()`` produced, which is also what the cache stores. ``hpc serve`` does not go
through here: its ``/api/snapshot.json`` hands out the cache file as it is on disk, without the
addition and the removal below. Keys are always present (``null`` rather than missing), so a
consumer can index instead of probing for existence.

One addition, made here and never stored: each ``section_status`` entry carries ``state`` (the
``model.Freshness`` value the other views word their labels from) and ``stale_after_s`` (the
threshold behind it). No age is written — a consumer has the timestamps, and an age would make the
same snapshot print differently from one second to the next.

One removal: the gate's bookkeeping per section (``failures``, ``failure_kind``, ``attempt_seq``) is
written to the cache and not here, so a section entry has five keys: ``last_attempt_at``,
``last_success_at``, ``error``, ``state`` and ``stale_after_s``. The connection's own failure state
is in the row's ``link``.

A number that is not finite (``nan``, ``inf``, which an old cache file may hold) is written as
``null``: JSON has no value for it, and Python's ``NaN`` and ``Infinity`` are not JSON.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from typing import TextIO

from ..model import FleetSnapshot, freshness, stale_after_s

_CACHE_ONLY = ("failures", "failure_kind", "attempt_seq")


def finite_only(value: object) -> object:
    """``value`` with every float that is not finite, at any depth of its dicts and lists, replaced by ``None``."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite_only(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_only(item) for item in value]
    return value


def dumps(snapshot: FleetSnapshot, *, indent: int | None = 2, now: datetime | None = None) -> str:
    """The snapshot as JSON text. ``indent=None`` gives the compact one-line form."""
    clock = now or datetime.now()
    doc = snapshot.to_json()
    for server, row in zip(snapshot.servers, doc["servers"], strict=True):
        for section, entry in (row["section_status"] or {}).items():
            for key in _CACHE_ONLY:
                entry.pop(key, None)
            entry["state"] = freshness(server, section, clock)[0].value
            entry["stale_after_s"] = stale_after_s(section)
    return json.dumps(finite_only(doc), indent=indent, sort_keys=False, ensure_ascii=False, allow_nan=False)


def write(snapshot: FleetSnapshot, stream: TextIO | None = None, *, indent: int | None = 2) -> None:
    """Print the snapshot as JSON, with the trailing newline a shell pipeline expects."""
    out = stream or sys.stdout
    out.write(dumps(snapshot, indent=indent))
    out.write("\n")
