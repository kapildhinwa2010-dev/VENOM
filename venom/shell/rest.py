"""A minimal REST API over the tool surface (#86 of the 100-feature plan).

The MCP stdio server (`venom/server.py`) serves hosts that speak JSON-RPC.
Some callers cannot: a notebook, a curl one-liner, another process on the
machine. This module exposes the SAME tool handlers over plain HTTP.

Safety boundary, not negotiable:

  * the server binds to the LOOPBACK interface only (127.0.0.1). Any other
    address raises at construction - this is a local development surface,
    and putting it on a network interface would expose the host's memory
    and (if wired) its write tools to that network;
  * no authentication is implemented, which is exactly why the loopback-only
    rule exists; it is stated here so nobody assumes otherwise;
  * it is stdlib-only (`http.server`), matching the project's zero-dependency
    core.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from venom.memory.store import MemoryStore
from venom.reflex.budget import Budget
from venom.tools.handlers import ToolHandlers
from venom.tools.schema import ALL_TOOLS

_LOOPBACK = ("127.0.0.1", "localhost", "::1")


def make_handler(h: ToolHandlers):
    """Bind a ToolHandlers into a request class (testable without a port)."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # noqa: A003 - silence stderr noise
            pass

        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - http.server API name
            if self.path in ("/health", "/tools"):
                if self.path == "/health":
                    self._send(200, h.call("venom.health", {}))
                else:
                    self._send(200, {"ok": True, "tools": [
                        t["name"] for t in ALL_TOOLS]})
                return
            self._send(404, {"ok": False, "error": "not_found",
                             "routes": ["GET /health", "GET /tools",
                                        "POST /tool"]})

        def do_POST(self):  # noqa: N802 - http.server API name
            if self.path != "/tool":
                self._send(404, {"ok": False, "error": "not_found",
                                 "routes": ["GET /health", "GET /tools",
                                            "POST /tool"]})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length) or b"{}")
            except Exception:  # noqa: BLE001 - malformed JSON is a client error
                self._send(400, {"ok": False, "error": "bad_json"})
                return
            name = req.get("name")
            if not name:
                self._send(400, {"ok": False, "error": "missing_name"})
                return
            # a new HTTP request is a new conversation turn: re-arm the cap
            h.budget.reset()
            self._send(200, h.call(str(name), req.get("args") or {}))

    return Handler


def serve(store: MemoryStore | None = None, budget: Budget | None = None,
          runtime=None, host: str = "127.0.0.1", port: int = 8765):
    """Start the loopback REST server (blocking). Returns the HTTPServer.

    `port=0` picks a free port - the tests use that; a real deployment picks
    its own.
    """
    if host not in _LOOPBACK:
        raise ValueError(
            f"refusing to bind non-loopback address {host!r}: this server has "
            "no authentication and must stay on 127.0.0.1")
    if runtime is not None:
        h = runtime.handlers()
    else:
        h = ToolHandlers(store or MemoryStore(), budget or Budget())
    server = ThreadingHTTPServer((host, port), make_handler(h))
    return server
