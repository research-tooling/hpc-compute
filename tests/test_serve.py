"""hpc serve: routing, status codes, and the bind-address refusal.

Each HTTP test starts a real ``ThreadingHTTPServer`` on ``127.0.0.1:0`` (OS-assigned port) inside the
test process, built through the exact ``make_handler`` factory ``hpc serve`` uses in production —
only the cache readers are swapped for fixture-backed closures, so these tests exercise the real
routing and status-code logic rather than a re-implementation of it. No probing, no ssh, no disk:
the autouse ``no_network`` fixture (see conftest.py) would fail the test if anything tried.
"""

import http.client
import json
import os
import socket
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta
from http.server import ThreadingHTTPServer

import pytest
from conftest import FIXTURE_CLUSTERS, FakeFleet

from compute import cache, cli, config, serve
from compute.model import FleetSnapshot, Kind, ServerSnapshot, Severity
from compute.probes import ssh
from compute.render import html

RAW = json.dumps({"schema_version": 1, "servers": []}).encode()


def _snapshot() -> FleetSnapshot:
    """One server, three minutes stale — enough for the page to carry a real severity class."""
    now = datetime.now()
    server = ServerSnapshot(
        name="vale", kind=Kind.SLURM, reachable=True, probed_at=now - timedelta(minutes=3), severity=Severity.WARN
    )
    return FleetSnapshot(generated_at=now, scope=["jobs"], servers=[server])


@contextmanager
def _serving(load_snapshot, load_bytes):
    """Run a real server against the given cache readers; yield its port."""
    handler = serve.make_handler(load_snapshot, load_bytes)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd.server_port
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


def _request(port: int, path: str, method: str = "GET", host: str | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, headers={"Host": host} if host is not None else {})
        resp = conn.getresponse()
        return resp.status, dict(resp.getheaders()), resp.read()
    finally:
        conn.close()


# --------------------------------------------------------------------------- /
def test_index_with_a_cache_renders_the_page_with_a_severity_class():
    with _serving(_snapshot, lambda: b"{}") as port:
        status, headers, body = _request(port, "/")
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    assert b"sev-" in body


def test_index_without_a_cache_is_503_with_a_plain_message():
    with _serving(lambda: None, lambda: b"{}") as port:
        status, headers, body = _request(port, "/")
    assert status == 503
    assert headers["Content-Type"].startswith("text/plain")
    assert b"no cache" in body.lower()


# --------------------------------------------------------------------------- /api/snapshot.json
def test_snapshot_json_returns_the_cache_bytes_verbatim():
    with _serving(_snapshot, lambda: RAW) as port:
        status, headers, body = _request(port, "/api/snapshot.json")
    assert status == 200
    assert headers["Content-Type"] == "application/json"
    assert body == RAW  # exactly what was "on disk" — not re-serialized through the model


def test_snapshot_json_without_a_cache_is_404():
    with _serving(_snapshot, lambda: None) as port:
        status, _, _ = _request(port, "/api/snapshot.json")
    assert status == 404


# --------------------------------------------------------------------------- /healthz
def test_healthz_reports_the_cache_age_in_seconds():
    with _serving(_snapshot, lambda: b"{}") as port:
        status, headers, body = _request(port, "/healthz")
    assert status == 200
    assert headers["Content-Type"].startswith("text/plain")
    text = body.decode()
    assert text.startswith("age_s=")
    assert 0 <= float(text.strip().removeprefix("age_s=")) < 3600  # the fixture is ~3 minutes stale


def test_healthz_without_a_cache_still_answers_200():
    with _serving(lambda: None, lambda: b"{}") as port:
        status, _, body = _request(port, "/healthz")
    assert status == 200
    assert body == b"age_s=none\n"


# --------------------------------------------------------------------------- --refresh
def test_one_refresh_pass_probes_stores_and_publishes_and_the_next_one_is_held(tmp_path, monkeypatch, probe_text):
    """A refresh pass probes what is due, stores it and publishes the page; a second pass inside every
    server's minimum interval opens no connection and still republishes the page."""
    monkeypatch.setenv(cache.STATE_ENV, str(tmp_path / "state"))
    monkeypatch.setenv(html.DATA_ENV, str(tmp_path / "data"))
    monkeypatch.setenv(config.CONFIG_ENV, str(FIXTURE_CLUSTERS))
    routes = {("vale", "queue"): "queue/vale_queue.txt", ("vale", "nodes"): "nodes/vale_sinfo.txt"}
    fleet = FakeFleet(probe_text, routes)
    monkeypatch.setattr(ssh, "run", fleet.run)

    serve._refresh_once()
    round_trips = len(fleet.calls)
    stored = {s.name: s for s in cache.load_cache().servers}
    assert fleet.round_trips("vale") == 1 and stored["vale"].jobs
    assert "vale" in html.default_path().read_text()

    html.default_path().unlink()
    serve._refresh_once()
    assert len(fleet.calls) == round_trips  # inside every floor: no ssh ...
    page = html.default_path().read_text()
    assert "vale" in page  # ... and the page is still republished
    assert "published by hpc serve --refresh" in page and "no server was due for a probe on this run" in page


def test_a_refresh_interval_shorter_than_the_gate_allows_is_raised_and_the_user_is_told(monkeypatch, capsys):
    monkeypatch.setenv(config.CONFIG_ENV, str(FIXTURE_CLUSTERS))
    started = []
    monkeypatch.setattr(serve, "main", lambda **kwargs: started.append(kwargs["refresh"]) or 0)

    assert cli.main(["serve", "--refresh", "5"]) == 0
    assert started == [10]  # the loop wakes for the boxes; a general pass leaves a cluster alone for 60 s
    note = capsys.readouterr().err
    assert note.startswith("note: --refresh 5 is shorter than the probe gate allows — effective interval: 10 s for elm, oak; ")
    assert (
        "60 s for altiplano, deucalion, launchonly, meluxina, musica-inn, musica-lnz, musica-vie, sparse, vale, vega" in note
        and note.count("\n") == 1
    )

    assert cli.main(["serve", "--refresh", "300"]) == 0 and cli.main(["serve"]) == 0
    assert started == [10, 300, 0] and capsys.readouterr().err == ""


# --------------------------------------------------------------------------- unknown paths + HEAD
def test_an_unknown_path_is_404():
    with _serving(_snapshot, lambda: RAW) as port:
        status, _, _ = _request(port, "/nope")
    assert status == 404


def test_head_matches_get_status_and_carries_no_body():
    with _serving(_snapshot, lambda: RAW) as port:
        for path, expect in [("/", 200), ("/api/snapshot.json", 200), ("/healthz", 200), ("/nope", 404)]:
            status, headers, body = _request(port, path, method="HEAD")
            assert status == expect, path
            assert body == b""  # HEAD never carries a body
            if status == 200:
                assert int(headers["Content-Length"]) > 0  # the length is still reported, just not sent


# --------------------------------------------------------------------------- bind validation
@pytest.mark.parametrize("addr", ["0.0.0.0", "::", "", "0", "0x0", "000.000.000.000", "0:0::0", "::ffff:0.0.0.0"])
def test_an_address_that_resolves_to_the_wildcard_is_refused(addr):
    with pytest.raises(serve.BindRefused):
        serve.resolve_bind(addr)


def test_loopback_and_any_other_explicit_address_resolve_to_what_is_bound():
    assert serve.resolve_bind("127.0.0.1") == (socket.AF_INET, "127.0.0.1")
    assert serve.resolve_bind("::1") == (socket.AF_INET6, "::1")
    assert serve.resolve_bind("localhost")[1] in ("127.0.0.1", "::1")
    assert serve.resolve_bind("100.64.1.2") == (socket.AF_INET, "100.64.1.2")  # e.g. a VPN address — named, so allowed


class _StoppedServer:
    """Stands in for the HTTP server in ``serve.main``: Ctrl-C as soon as it is started."""

    server_port = 8787

    def serve_forever(self):
        raise KeyboardInterrupt

    def server_close(self):
        pass


@pytest.mark.parametrize(
    ("addr", "warned"), [("127.0.0.1", False), ("127.0.0.2", False), ("::1", False), ("100.64.1.2", True)]
)
def test_only_an_address_outside_loopback_is_warned_about(monkeypatch, capsys, addr, warned):
    bound = []
    monkeypatch.setattr(serve, "make_server", lambda *args: bound.append(args[:2]) or _StoppedServer())
    assert serve.main(bind=addr) == 0
    assert bound == [serve.resolve_bind(addr)]
    assert ("reachable from anywhere" in capsys.readouterr().err) is warned


def test_a_wildcard_spelling_is_refused_before_anything_is_bound(monkeypatch, capsys):
    monkeypatch.setattr(serve, "make_server", lambda *args: pytest.fail("bound"))
    assert serve.main(bind="0") == 1
    assert "refusing to bind '0'" in capsys.readouterr().err


def test_the_server_listens_on_ipv6_loopback():
    try:
        httpd = serve.make_server(socket.AF_INET6, "::1", 0, serve.make_handler(_snapshot, lambda: RAW))
    except OSError:
        pytest.skip("this machine has no IPv6 loopback")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("::1", httpd.server_port, timeout=5)
        conn.request("GET", "/healthz")
        assert conn.getresponse().status == 200
        conn.close()
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


# --------------------------------------------------------------------------- the handler's own behavior
@pytest.mark.parametrize("host", ["evil.example", "evil.example:8787", "127.0.0.1.evil.example", "localhost.evil.example", "", "[::2]"])
def test_a_request_for_any_other_host_name_is_refused_on_every_route(host):
    """DNS rebinding: a page on another site whose name points at 127.0.0.1 must not read the cache."""
    with _serving(_snapshot, lambda: RAW) as port:
        for path in ("/", "/api/snapshot.json", "/healthz"):
            status, headers, body = _request(port, path, host=host)
            assert status == 403 and body == b"forbidden host\n", (path, host)
            assert headers["X-Content-Type-Options"] == "nosniff"


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.1:1", "localhost", "LOCALHOST:8787", "localhost:9000"])
def test_the_bind_address_and_localhost_are_accepted_with_or_without_a_port(host):
    with _serving(_snapshot, lambda: RAW) as port:
        assert _request(port, "/healthz", host=host)[0] == 200


def test_a_name_given_to_bind_is_accepted_beside_the_address_it_resolved_to():
    handler = serve.make_handler(_snapshot, lambda: RAW, ("gpu-box.vpn.example",))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        assert _request(httpd.server_port, "/healthz", host="gpu-box.vpn.example:8787")[0] == 200
        assert _request(httpd.server_port, "/healthz", host="other.vpn.example")[0] == 403
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


def test_the_ipv6_loopback_host_is_accepted_when_bound_there():
    try:
        httpd = serve.make_server(socket.AF_INET6, "::1", 0, serve.make_handler(_snapshot, lambda: RAW))
    except OSError:
        pytest.skip("this machine has no IPv6 loopback")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("::1", httpd.server_port, timeout=5)
        conn.request("GET", "/healthz", headers={"Host": f"[::1]:{httpd.server_port}"})
        assert conn.getresponse().status == 200
        conn.close()
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


@pytest.mark.parametrize("path", ["/", "/api/snapshot.json", "/healthz", "/nothing"])
def test_every_answer_forbids_sniffing_and_everything_but_inline_css(path):
    with _serving(_snapshot, lambda: RAW) as port:
        _, headers, _ = _request(port, path)
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Content-Security-Policy"] == "default-src 'none'; style-src 'unsafe-inline'"


def test_the_server_header_does_not_name_the_python_version():
    with _serving(_snapshot, lambda: RAW) as port:
        _, headers, _ = _request(port, "/healthz")
    assert headers["Server"] == "compute-serve/1"


def test_a_cache_that_cannot_be_read_is_a_503_on_every_route_and_one_line_on_stderr(capsys):
    def unreadable():
        raise serve.CacheUnreadable("last.json cannot be read")

    with _serving(unreadable, unreadable) as port:
        answers = [_request(port, path)[0] for path in ("/", "/api/snapshot.json", "/healthz")]
    assert answers == [503, 503, 503]
    err = capsys.readouterr().err
    assert err.count("last.json cannot be read") == 3 and "Traceback" not in err


def test_any_error_while_answering_is_a_500_with_a_one_line_body_and_one_line_on_stderr(capsys):
    def broken():
        raise AttributeError("'NoneType' object has no attribute 'name'")

    with _serving(broken, broken) as port:
        answers = [_request(port, path) for path in ("/", "/api/snapshot.json", "/healthz")]
        head = _request(port, "/", "HEAD")
    assert [(status, body) for status, _headers, body in answers] == [(500, b"internal error\n")] * 3
    assert head[0] == 500 and head[2] == b""
    err = capsys.readouterr().err
    assert err.count("AttributeError") == 4 and len(err.splitlines()) == 4 and "Traceback" not in err


@pytest.mark.parametrize("damage", ["old schema", "null server"])
def test_every_route_answers_a_cache_this_version_cannot_read_with_503(tmp_path, monkeypatch, capsys, damage):
    _registry_and_cache(tmp_path, monkeypatch, None)
    cache.write(FleetSnapshot(servers=[ServerSnapshot(name="kept", kind=Kind.BOX)]))
    doc = json.loads(cache.cache_path().read_text())
    if damage == "old schema":
        doc["schema_version"] = 1
    else:
        doc["servers"].append(None)
    cache.cache_path().write_text(json.dumps(doc))
    with _serving(serve.configured_snapshot, serve.configured_document) as port:
        answers = [_request(port, path)[0] for path in ("/", "/api/snapshot.json", "/healthz")]
    assert answers == [503, 503, 503]
    assert "Traceback" not in capsys.readouterr().err


def test_an_idle_connection_is_closed(monkeypatch):
    monkeypatch.setattr(serve, "REQUEST_TIMEOUT_S", 0.3)
    with _serving(_snapshot, lambda: RAW) as port:
        with socket.create_connection(("127.0.0.1", port), timeout=5) as idle:
            assert idle.recv(1) == b""  # closed by the server, long before the client's own 5 s


# --------------------------------------------------------------------------- the cache readers
def _registry_and_cache(tmp_path, monkeypatch, cache_text: str | bytes | None) -> None:
    registry = tmp_path / "clusters"
    registry.mkdir(parents=True)
    (registry / "kept.yaml").write_text("name: kept\nscheduler: none\n")
    monkeypatch.setenv(config.CONFIG_ENV, str(registry))
    monkeypatch.setenv(cache.STATE_ENV, str(tmp_path / "state"))
    if isinstance(cache_text, str):
        cache.cache_path().parent.mkdir(parents=True)
        cache.cache_path().write_text(cache_text)
    elif isinstance(cache_text, bytes):
        cache.cache_path().parent.mkdir(parents=True)
        cache.cache_path().write_bytes(cache_text)


def test_a_server_removed_from_the_registry_is_not_published(tmp_path, monkeypatch):
    _registry_and_cache(tmp_path, monkeypatch, None)
    cache.write(FleetSnapshot(servers=[ServerSnapshot(name="kept"), ServerSnapshot(name="removed")]))
    assert [s.name for s in serve.configured_snapshot().servers] == ["kept"]
    assert [s["name"] for s in json.loads(serve.configured_document())["servers"]] == ["kept"]
    assert {s.name for s in cache.load_cache().servers} == {"kept", "removed"}  # the file itself keeps both


def test_a_corrupt_or_unreadable_cache_is_reported_and_a_missing_one_is_none(tmp_path, monkeypatch):
    _registry_and_cache(tmp_path, monkeypatch, None)
    assert serve.configured_snapshot() is None and serve.configured_document() is None
    _registry_and_cache(tmp_path / "corrupt", monkeypatch, '{"schema_version": 3, "servers": [')
    for reader in (serve.configured_snapshot, serve.configured_document):
        with pytest.raises(serve.CacheUnreadable):
            reader()
    _registry_and_cache(tmp_path / "unreadable", monkeypatch, b"")
    cache.cache_path().chmod(0)
    if os.access(cache.cache_path(), os.R_OK):
        pytest.skip("running as a user who reads any file")
    for reader in (serve.configured_snapshot, serve.configured_document):
        with pytest.raises(serve.CacheUnreadable):
            reader()


def test_a_refresh_pass_can_be_stopped_and_publishes_only_configured_servers(tmp_path, monkeypatch):
    _registry_and_cache(tmp_path, monkeypatch, None)
    monkeypatch.setenv(html.DATA_ENV, str(tmp_path / "data"))
    cache.write(FleetSnapshot(servers=[ServerSnapshot(name="removed", kind=Kind.BOX)]))
    events = []

    def run(alias, command, *, timeout=25.0, cancel_event=None):
        events.append(cancel_event)
        return ssh.ProbeResult(rc=255, stderr="ssh: connect to host kept: Connection refused\n")

    monkeypatch.setattr(ssh, "run", run)
    stop = threading.Event()
    serve._refresh_once(stop)
    assert events and all(event is stop for event in events)
    page = html.default_path().read_text()
    assert "kept" in page and "removed" not in page
