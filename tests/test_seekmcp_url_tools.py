"""Behavioural tests for seekmcp's fetch_url / post_url against a local HTTP server.

Why this file exists (review 2026-12-03): every other seekmcp test only greps the
module SOURCE for strings — none executes the tools — so two regressions in the
2026-12-03 fix set passed a 1335-test suite:

  * `async for chunk in response.iter_bytes()` — httpx's iter_bytes is a SYNC
    generator, so every fetch_url call raised TypeError;
  * a plain `def` request hook on httpx.AsyncClient — httpx `await`s request
    hooks, so EVERY fetch_url / post_url call died with
    "object NoneType can't be used in 'await' expression" (the original proof
    had only exercised the sync httpx.Client).

These tests call the real tool functions. The internal-URL guard is swapped for
a path-based fake so the tools may talk to the loopback test server; the last
test pins the real guard separately.
"""

import asyncio
import gc
import importlib
import inspect
import json
import sys
import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (PROJECT_ROOT, PROJECT_ROOT / "tools" / "seekmcp"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BIG = b"x" * 5000


def _run(coro):
    """Run on a LOCAL event loop — not asyncio.run(), which leaves
    `set_event_loop(None)` behind and breaks later tests on Python 3.13+
    (same convention as tests/test_bug_fixes_medium.py::_run).

    The loop is shut down properly (``shutdown_asyncgens``) before it is
    closed: an oversize body is abandoned mid-stream, and httpx/httpcore nest
    several async generators to yield it. They are finalized asynchronously by
    the loop's asyncgen hook — closing the loop first leaves their ``aclose()``
    un-awaited ("RuntimeWarning: coroutine method 'aclose' of ... was never
    awaited"). A long-lived loop runs that finaliser right after the request;
    a loop that dies with the test must run it explicitly."""
    loop = asyncio.new_event_loop()
    try:
        result = loop.run_until_complete(coro)
        gc.collect()                                   # hand abandoned generators over now
        loop.run_until_complete(loop.shutdown_asyncgens())
        return result
    finally:
        loop.close()


def _run_clean(coro):
    """_run, with RuntimeWarning / DeprecationWarning turned into failures.

    Pins two hygiene points: aborting an oversize body leaves no generator
    un-finalized once the loop is shut down properly, and a raw str POST body
    goes through httpx ``content=`` (``data=<str>`` is deprecated)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("error", DeprecationWarning)
        return _run(coro)


class _Server:
    """Loopback HTTP/1.1 server with canned routes; records every path hit."""

    def __init__(self):
        self.hits: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, status, body=b"", ctype="text/plain; charset=utf-8",
                      location=None):
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                if location:
                    self.send_header("Location", location)
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _route(self):
                outer.hits.append(self.path)
                n = int(self.headers.get("Content-Length") or 0)
                req_body = self.rfile.read(n) if n else b""
                p = self.path
                if p == "/ok":
                    self._send(200, b"hello world")
                elif p == "/json":
                    self._send(200, b'{"a": 1, "b": [1, 2]}', "application/json")
                elif p == "/big":
                    self._send(200, BIG)
                elif p == "/echo":
                    echo = json.dumps({"method": self.command, "len": len(req_body)})
                    self._send(200, echo.encode(), "application/json")
                elif p == "/hop302":
                    self._send(302, location="/echo")
                elif p == "/hop307":
                    self._send(307, location="/echo")
                elif p == "/hop-int":
                    self._send(302, location="/internal")
                elif p == "/internal":
                    self._send(200, b"secret")
                else:
                    self._send(404, b"nope")

            do_GET = _route
            do_POST = _route

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._srv.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def stop(self):
        self._srv.shutdown()
        self._srv.server_close()


@pytest.fixture
def srv():
    s = _Server()
    try:
        yield s
    finally:
        s.stop()


@pytest.fixture
def seekmcp(monkeypatch):
    mod = importlib.import_module("seekmcp_fastmcp")
    # The real guard refuses all of 127.0.0.1/8. Use a path-based stand-in so the
    # tools can reach the loopback server; fetch_url/post_url and the redirect
    # hook all resolve `_is_internal_url` from module globals at call time.
    monkeypatch.setattr(
        mod, "_is_internal_url",
        lambda url: urlsplit(url).path == "/internal", raising=True)
    return mod


# --- the two regressions, pinned directly -----------------------------------


def test_request_hook_is_a_coroutine_function(seekmcp):
    # httpx.AsyncClient does `await hook(request)`; a sync hook breaks EVERY call.
    assert inspect.iscoroutinefunction(seekmcp._guard_internal_request)


def test_fetch_url_returns_body(seekmcp, srv):
    out = _run(seekmcp.fetch_url(url=f"{srv.url}/ok", timeout=5, use_cache=False,
                                format="text"))
    assert out.startswith("## Web Reader Results"), out
    assert "hello world" in out


# --- fetch_url --------------------------------------------------------------


def test_fetch_url_parses_json(seekmcp, srv):
    out = _run(seekmcp.fetch_url(url=f"{srv.url}/json", timeout=5,
                                response_type="json", format="text"))
    assert '"a": 1' in out, out


def test_fetch_url_rejects_oversize(seekmcp, srv):
    out = _run_clean(seekmcp.fetch_url(url=f"{srv.url}/big", timeout=5, max_size=2048))
    assert out == "Error: Content size exceeds maximum allowed size (2,048 bytes)."


def test_fetch_url_blocks_internal_redirect(seekmcp, srv):
    out = _run(seekmcp.fetch_url(url=f"{srv.url}/hop-int", timeout=5))
    assert out == "Error: Redirected to internal URL"
    assert "/internal" not in srv.hits, "redirect target was requested anyway"


def test_fetch_url_follows_safe_redirect(seekmcp, srv):
    out = _run(seekmcp.fetch_url(url=f"{srv.url}/hop302", timeout=5,
                                response_type="json", format="text"))
    assert '"method": "GET"' in out, out


# --- post_url ---------------------------------------------------------------


def test_post_url_sends_body(seekmcp, srv):
    # _run_clean: a raw str body must not trigger httpx's "use content=" deprecation
    out = _run_clean(seekmcp.post_url(url=f"{srv.url}/echo", data="a=1", timeout=5))
    assert out.startswith("## POST URL Results"), out
    assert '"method": "POST"' in out and '"len": 3' in out, out


def test_post_url_307_keeps_method_and_body(seekmcp, srv):
    # A 307 re-sends the POST body to the redirect target — which is why the
    # redirect guard has to run BEFORE the request, not after.
    out = _run(seekmcp.post_url(url=f"{srv.url}/hop307", data="a=1", timeout=5))
    assert '"method": "POST"' in out and '"len": 3' in out, out


def test_post_url_302_becomes_get(seekmcp, srv):
    # httpx semantics: a 302 to a POST is re-issued as GET without the body.
    out = _run(seekmcp.post_url(url=f"{srv.url}/hop302", data="a=1", timeout=5))
    assert '"method": "GET"' in out and '"len": 0' in out, out


def test_post_url_blocks_internal_redirect(seekmcp, srv):
    out = _run(seekmcp.post_url(url=f"{srv.url}/hop-int", data="a=1", timeout=5))
    assert out == "Error: Redirected to internal URL"
    assert "/internal" not in srv.hits, "redirect target was posted to anyway"


def test_post_url_rejects_oversize(seekmcp, monkeypatch, srv):
    # post_url has no max_size parameter — it relies on the module ceiling.
    monkeypatch.setattr(seekmcp, "_MAX_RESPONSE_BYTES", 1024)
    out = _run_clean(seekmcp.post_url(url=f"{srv.url}/big", data="a=1", timeout=5))
    assert out == "Error: Response size exceeds maximum allowed size (1,024 bytes)."


# --- the shipped guard itself (no fake) -------------------------------------


def test_real_internal_guard_refuses_loopback():
    mod = importlib.import_module("seekmcp_fastmcp")
    out = _run(mod.fetch_url(url="http://127.0.0.1:9/x", timeout=5))
    assert out == "Error: Internal URLs are not allowed for security reasons"
    out = _run(mod.post_url(url="http://127.0.0.1:9/x", data="a=1", timeout=5))
    assert out == "Error: Internal URLs are not allowed for security reasons"
