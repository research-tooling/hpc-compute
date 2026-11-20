"""Serve the on-disk cache over HTTP.

This module serves the cache file and probes nothing itself, except in the optional refresh loop,
which calls the same ``refresh`` and ``render.html`` functions as every other command. It has three
routes on ``http.server.ThreadingHTTPServer`` and no dependency beyond the standard library.

Every view shows only the servers configured now: the rows a removed server left in the cache file
stay in the file, and are not published.

Binding defaults to loopback. The page carries real cluster usernames and job names, so an address
that resolves to a wildcard (``0.0.0.0``, ``::``, and every other spelling of them, such as ``0``)
is refused rather than warned about, because that mistake is not easily undone. Any other address
that is not a loopback one (a VPN address, say) is allowed with a one-line warning: the user asked
for it by naming it.
"""

from __future__ import annotations

import ipaddress
import json
import os
import socket
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import cache, collect, config, gate, refresh
from .model import FleetSnapshot
from .render.html import HELD
from .render.html import render as render_page
from .render.html import write as write_page
from .render.jsonout import finite_only

DEFAULT_PORT = 8787
#: Quiet by default (see ``Handler.log_message``) — set to opt into the default per-request logging.
LOG_ENV = "COMPUTE_SERVE_LOG"
#: Seconds a connection may stay silent before it is closed, so an idle client does not hold a thread.
REQUEST_TIMEOUT_S = 15.0


class BindRefused(ValueError):
    """The ``--bind`` address cannot or must not be bound; the message says why."""


class CacheUnreadable(Exception):
    """The cache file exists but cannot be read as a cache document; the message says why."""


def _ip(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    return ipaddress.ip_address(text.split("%", 1)[0])  # without an IPv6 zone (`fe80::1%eth0`)


def _wildcard(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    mapped = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) else None
    return ip.is_unspecified or (mapped is not None and mapped.is_unspecified)


def resolve_bind(addr: str) -> tuple[socket.AddressFamily, str]:
    """The address family and the numeric address that ``addr`` binds, or ``BindRefused``.

    The address is resolved first and checked after, the way the socket would see it: ``0``, ``0x0``
    and ``000.000.000.000`` are all ``0.0.0.0``. A name with several addresses is refused when any of
    them is a wildcard; otherwise its first address is the one bound.
    """
    if not addr:
        raise BindRefused("bind address must not be empty")
    try:
        infos = socket.getaddrinfo(addr, None, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as exc:
        raise BindRefused(f"cannot resolve the bind address {addr!r} — {exc}") from exc
    found = [(info[0], info[4][0]) for info in infos if info[0] in (socket.AF_INET, socket.AF_INET6)]
    if not found:
        raise BindRefused(f"the bind address {addr!r} has no IPv4 or IPv6 address")
    if any(_wildcard(_ip(address)) for _family, address in found):
        raise BindRefused(
            f"refusing to bind {addr!r}, which is the wildcard address (this page carries cluster usernames)"
            " — pass a specific address with --bind"
        )
    return found[0]


def make_server(family: socket.AddressFamily, address: str, port: int, handler) -> ThreadingHTTPServer:
    """A threading HTTP server listening on ``address`` (IPv4 or IPv6, as ``family`` says)."""

    class Server(ThreadingHTTPServer):
        address_family = family

    return Server((address, port), handler)


def _configured(snapshot: FleetSnapshot) -> FleetSnapshot:
    """``snapshot`` limited to the servers configured now, in the snapshot's own order."""
    names = {cfg.name for cfg in config.load_clusters()}
    return cache.subset(snapshot, [s.name for s in snapshot.servers if s.name in names])


def configured_snapshot() -> FleetSnapshot | None:
    """The cache limited to the servers configured now; ``None`` when there is no cache file yet."""
    path = cache.cache_path()
    if not path.is_file():
        return None
    return _configured(_read(path))


def _read(path) -> FleetSnapshot:
    """The cache file at ``path`` as a snapshot, or ``CacheUnreadable``: whatever stops the reader is a
    file this version cannot read, and all three routes answer it the same way."""
    try:
        snapshot = cache.load_cache(path)
    except Exception as exc:  # noqa: BLE001 — a damaged file the reader does not catch itself
        raise CacheUnreadable(f"{path} cannot be read — {type(exc).__name__}: {exc}") from exc
    if snapshot is None:
        raise CacheUnreadable(f"{path} cannot be read, or is not a cache document this version reads")
    return snapshot


def configured_document() -> bytes | None:
    """``last.json`` as stored, without the rows of servers that are not configured now; ``None`` when
    there is no cache file yet. A file the other two routes cannot read (an older schema, a damaged
    file) raises ``CacheUnreadable`` here too, and a number that is not finite is written as ``null``."""
    path = cache.cache_path()
    try:
        doc = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise CacheUnreadable(f"{path} cannot be read as JSON — {exc}") from exc
    _read(path)
    names = {cfg.name for cfg in config.load_clusters()}
    doc["servers"] = [s for s in doc["servers"] if isinstance(s, dict) and s.get("name") in names]
    return json.dumps(finite_only(doc), ensure_ascii=False, allow_nan=False).encode("utf-8")


#: Sent with every answer: the page needs inline CSS and nothing else, and no route serves a type
#: a browser should guess at.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'",
}
#: Host names that always reach the server, besides the address it is bound to.
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1"})


def host_name(header: str | None) -> str:
    """The host part of a ``Host`` header: lower case, without the port, without ``[]`` around an IPv6 address."""
    value = (header or "").strip().lower()
    if value.startswith("["):
        return value[1:].split("]", 1)[0]
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def make_handler(load_snapshot, load_bytes, bind_names: tuple[str, ...] = ()):
    """Build a request handler bound to injectable cache readers.

    A request whose ``Host`` header names anything but the address the server is bound to,
    ``localhost``, ``127.0.0.1`` or one of ``bind_names`` (what ``--bind`` was given as) is refused
    with ``403``: a web page on another site cannot then read the cluster usernames in this one
    through a DNS name it points at the loopback address (DNS rebinding). The port is not compared,
    so a forwarded port (``ssh -L``) still works.

    Production wires ``configured_snapshot`` / ``configured_document``; tests wire fixture-backed
    fakes so the routes can be exercised without a file on disk at all. A reader raises
    ``CacheUnreadable`` for a cache file it cannot read, which is answered with ``503``.
    """

    class Handler(BaseHTTPRequestHandler):
        server_version = "compute-serve/1"
        timeout = REQUEST_TIMEOUT_S

        def version_string(self) -> str:
            return self.server_version  # the standard library would add the Python version

        def log_message(self, fmt, *args) -> None:
            if os.environ.get(LOG_ENV) == "1":
                super().log_message(fmt, *args)

        def log_error(self, fmt, *args) -> None:
            BaseHTTPRequestHandler.log_message(self, fmt, *args)  # errors reach stderr whatever LOG_ENV says

        def do_GET(self) -> None:
            self._route(body=True)

        def do_HEAD(self) -> None:
            self._route(body=False)

        def _host_allowed(self) -> bool:
            allowed = LOCAL_HOSTS | {host_name(self.server.server_address[0])} | {n.lower().strip("[]") for n in bind_names}
            return host_name(self.headers.get("Host")) in allowed

        def _route(self, *, body: bool) -> None:
            path = self.path.split("?", 1)[0]
            if not self._host_allowed():
                self._send(403, b"forbidden host\n", "text/plain; charset=utf-8", body)
                return
            try:
                if path == "/":
                    self._index(body)
                elif path == "/api/snapshot.json":
                    self._snapshot_json(body)
                elif path == "/healthz":
                    self._healthz(body)
                else:
                    self._send(404, b"not found\n", "text/plain; charset=utf-8", body)
            except CacheUnreadable as exc:
                self.log_error("%s", exc)
                self._send(503, b"the cache file cannot be read\n", "text/plain; charset=utf-8", body)
            except ConnectionError:
                return  # the client has gone: there is no one to answer
            except Exception as exc:  # noqa: BLE001 — a client gets an answer, never a closed connection
                self.log_error("%s", f"{path}: {type(exc).__name__}: {exc}".replace("\n", " "))
                self._send(500, b"internal error\n", "text/plain; charset=utf-8", body)

        def _index(self, body: bool) -> None:
            snap = load_snapshot()
            if snap is None:
                self._send(503, b"no cache yet\n", "text/plain; charset=utf-8", body)
                return
            page = render_page(snap, now=datetime.now(), publisher="hpc serve, from the cache").encode("utf-8")
            self._send(200, page, "text/html; charset=utf-8", body)

        def _snapshot_json(self, body: bool) -> None:
            raw = load_bytes()
            if raw is None:
                self._send(404, b"no cache yet\n", "text/plain; charset=utf-8", body)
                return
            self._send(200, raw, "application/json", body)

        def _healthz(self, body: bool) -> None:
            snap = load_snapshot()
            age = cache.age_s(snap) if snap is not None else None
            text = (f"age_s={age:.0f}\n" if age is not None else "age_s=none\n").encode("ascii")
            self._send(200, text, "text/plain; charset=utf-8", body)

        def _send(self, code: int, payload: bytes, content_type: str, body: bool) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            for name, value in SECURITY_HEADERS.items():
                self.send_header(name, value)
            self.end_headers()
            if body:
                self.wfile.write(payload)

    return Handler


def _refresh_once(cancel_event: threading.Event | None = None) -> None:
    """One pass of the refresh loop: probe what the gate allows, then republish the page from the cache.

    A general pass, so however small ``--refresh`` is set, a cluster is asked for its queue at most
    once a minute and for its budget every 13 minutes — and not at all for whatever a manual ``hpc`` or the
    timer attempted more recently than that. Setting ``cancel_event`` stops the running ssh calls.
    """
    cfgs = config.load_clusters()
    if not cfgs:
        return
    outcome = refresh.run(cfgs, collect.ALL_SECTIONS, policy=gate.Policy.general(), cancel_event=cancel_event)
    if outcome.warning:
        print(f"hpc serve: {outcome.warning}", file=sys.stderr)
    # The document on disk, not this pass's rows: the page shows every configured server the cache knows.
    if outcome.cached is not None:
        held = not any(decision.probe for decision in outcome.decisions.values())
        page = _configured(outcome.cached)
        write_page(page, publisher="hpc serve --refresh", stale=outcome.guarded, reused=HELD if held else None)


def _refresh_loop(interval: float, stop: threading.Event) -> None:
    """Body of the ``--refresh N`` daemon thread: ``_refresh_once``, every ``interval`` seconds, until
    ``stop`` is set — which also stops the ssh calls of a pass in flight.

    An error in one pass is logged and the next pass runs as usual: one bad round-trip must not end
    the refresh until the process is restarted.
    """
    while True:
        try:
            _refresh_once(stop)
        except Exception as exc:  # noqa: BLE001 — the refresh loop must never die
            print(f"hpc serve: refresh error: {type(exc).__name__}: {exc}", file=sys.stderr)
        if stop.wait(interval):
            return


def main(*, bind: str = "127.0.0.1", port: int = DEFAULT_PORT, refresh: float = 0) -> int:
    """Start the HTTP server and block until Ctrl-C. Returns the process exit code."""
    try:
        family, address = resolve_bind(bind)
    except BindRefused as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not _ip(address).is_loopback:
        print(f"warning: binding {bind} — reachable from anywhere that can route to it", file=sys.stderr)

    httpd = make_server(family, address, port, make_handler(configured_snapshot, configured_document, (bind,)))
    stop = threading.Event()
    if refresh > 0:
        threading.Thread(target=_refresh_loop, args=(refresh, stop), daemon=True, name="compute-serve-refresh").start()
    host = f"[{bind}]" if ":" in bind else bind
    print(f"hpc serve: http://{host}:{httpd.server_port}/  (cache only; Ctrl-C to stop)", file=sys.stderr)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("hpc serve: shutting down", file=sys.stderr)
    finally:
        stop.set()
        httpd.server_close()
    return 0
