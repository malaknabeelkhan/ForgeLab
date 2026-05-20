"""Health check HTTP server for Kubernetes liveness/readiness probes."""
from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Optional

logger = logging.getLogger(__name__)
_ready: bool = False


def set_ready(ready: bool = True) -> None:
    global _ready
    _ready = ready


def is_ready() -> bool:
    return _ready


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/health":
            self._respond(200, {"status": "ok"})
        elif self.path.rstrip("/") == "/ready":
            self._respond(200 if _ready else 503, {"ready": _ready})
        else:
            self.send_error(404)

    def _respond(self, code: int, body: dict) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def log_message(self, *args): pass  # silence access log


def start_health_server(port: int = 8080) -> Optional[threading.Thread]:
    try:
        server = HTTPServer(("", port), _HealthHandler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        logger.info("Health server on :%d  GET /health  GET /ready", port)
        return t
    except OSError as e:
        logger.warning("Health server failed on :%d: %s", port, e)
        return None
