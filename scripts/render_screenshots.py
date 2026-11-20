"""Render the images the README shows, from the redacted test fixtures: no ssh, no real fleet.

    uv run --group dev python scripts/render_screenshots.py [--watch-only] [OUTPUT_DIR]

Writes ``overview.svg`` (the ``hpc`` overview table) and ``watch.svg`` (the ``hpc watch``
dashboard) into ``docs/img/``, or into OUTPUT_DIR; ``--watch-only`` writes ``watch.svg`` alone. The
fleet is the one the golden files under ``tests/golden/`` are rendered from: the recorded probe
output in ``tests/fixtures/``, served by the test suite's fake remote shell
(``tests/conftest.py::FakeFleet``), so an image changes only when the view or the fixtures do. Run it
again after a change to either and commit the result.
"""

from __future__ import annotations

import asyncio
import io
import os
import re
import sys
import tempfile
from datetime import date
from pathlib import Path

from rich.console import Console
from rich.text import Text

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from conftest import FakeFleet  # noqa: E402
from test_render_terminal import FLEET, ROUTES, TODAY  # noqa: E402

from compute import cache, collect, config  # noqa: E402
from compute.model import FleetSnapshot, ServerSnapshot  # noqa: E402
from compute.probes import ssh  # noqa: E402
from compute.render import terminal, ui  # noqa: E402
from compute.watch import HPCWatchApp  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
#: Illustration only: the fixture file leaves this server's end date unset (see `fixture_fleet`).
GRANT_WITH_END = "deucalion"
GRANT_END = date(2027, 1, 31)
OVERVIEW_WIDTH = 120
WATCH_SIZE = (120, 34)


def fixture_fleet() -> FleetSnapshot:
    """Collect the redacted fleet the way the test suite does, with every local lookup switched off."""
    ssh.run = FakeFleet(lambda path: (FIXTURES / path).read_text(), ROUTES).run
    ssh.local_auth = lambda alias, **_kwargs: ssh.AUTH_UNKNOWN
    ssh.local_auth_since = lambda alias, **_kwargs: None
    config.socket.gethostname = lambda: "offline-test-host"
    config.local_hostnames.cache_clear()
    clusters = {c.name: c for c in config.load_clusters(FIXTURES / "clusters")}
    # No server of this fleet declares an end date in its fixture file, and the views leave the ENDS
    # column out when it is empty. The images should show it, so one grant gets a date here.
    for allocation in clusters[GRANT_WITH_END].allocations.values():
        allocation.ends = GRANT_END
    return collect.collect([clusters[name] for name in FLEET], today=TODAY)


def strip_font_face(svg: str) -> str:
    """``svg`` without its ``@font-face`` rules. Rich and Textual name a Fira Code web font on a CDN
    there, so an image that carries them makes a network request when it is opened. The
    ``font-family`` stacks stay (``Fira Code, monospace``): a viewer without the font uses monospace."""
    return re.sub(r"[ \t]*@font-face\s*\{[^}]*\}[ \t]*\n?", "", svg)


def ansi_to_svg(text: str, *, width: int, title: str) -> str:
    """A terminal window around ``text`` (which carries ANSI color), as Rich draws it."""
    console = Console(record=True, width=width, file=io.StringIO(), force_terminal=True, color_system="standard")
    console.print(Text.from_ansi(text), no_wrap=True, crop=False, overflow="ignore")
    return strip_font_face(console.export_svg(title=title))


class _StillController:
    """The interface ``HPCWatchApp`` consumes, holding one snapshot and probing nothing."""

    def __init__(self, snapshot: FleetSnapshot) -> None:
        self.snapshot = snapshot
        self.paused = False
        self.in_flight: tuple[str, ...] = ()
        self.next_due: float | None = None
        self.last_error: dict[str, str] = {}
        self.refreshing = False

    def tick(self) -> list[ServerSnapshot]:
        return []

    def refresh(self) -> None:
        pass

    def toggle_pause(self) -> bool:
        self.paused = not self.paused
        return self.paused

    def stop(self) -> None:
        pass


async def watch_svg(snapshot: FleetSnapshot, out: Path) -> None:
    app = HPCWatchApp(_StillController(snapshot))  # type: ignore[arg-type]
    async with app.run_test(size=WATCH_SIZE) as pilot:
        app.title = "hpc watch"  # the window title of the exported image
        await pilot.pause()
        app.save_screenshot(filename=out.name, path=str(out.parent))
    out.write_text(strip_font_face(out.read_text()))


def main() -> None:
    args = [arg for arg in sys.argv[1:] if arg != "--watch-only"]
    with_overview = "--watch-only" not in sys.argv[1:]
    out = Path(args[0]) if args else ROOT / "docs" / "img"
    out.mkdir(parents=True, exist_ok=True)
    os.environ.pop("NO_COLOR", None)
    with tempfile.TemporaryDirectory() as state:
        os.environ[cache.STATE_ENV] = state  # a collected budget appends to the history file there
        snapshot = fixture_fleet()
        written = [out / "watch.svg"]
        if with_overview:
            ui.set_color_mode("always")
            overview = terminal.render_overview(snapshot, width=OVERVIEW_WIDTH)
            (out / "overview.svg").write_text(ansi_to_svg(overview, width=OVERVIEW_WIDTH, title="hpc"))
            ui.set_color_mode("auto")
            written.insert(0, out / "overview.svg")
        asyncio.run(watch_svg(snapshot, out / "watch.svg"))
    print("wrote " + " and ".join(str(path) for path in written))


if __name__ == "__main__":
    main()
