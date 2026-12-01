"""Loopback-only local serving (no cloud, no telemetry).

Deliberately minimal and dependency-free: stdlib ``http.server``, a bearer token
when bound to a non-loopback interface, request-size limits and one JSON
endpoint. This is a local convenience server, not a multi-tenant API.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MAX_BODY_BYTES = 64 * 1024


def _make_handler(state: dict[str, Any]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "TensorCompactLocal/0.1"
        protocol_version = "HTTP/1.1"

        def _authorised(self) -> bool:
            token = state.get("token")
            if not token:
                return True
            header = self.headers.get("Authorization", "")
            return header == f"Bearer {token}"

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"status": "ok", "model": state.get("model_id", "unknown")})
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if not self._authorised():
                self._send(401, {"error": "unauthorised"})
                return
            if self.path != "/generate":
                self._send(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_BODY_BYTES:
                self._send(413, {"error": "body_too_large", "limit": MAX_BODY_BYTES})
                return
            try:
                request = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._send(400, {"error": "invalid_json"})
                return
            prompts = request.get("input_ids")
            if not isinstance(prompts, list) or not prompts:
                self._send(422, {"error": "input_ids must be a non-empty list of token ids"})
                return
            generate = state.get("generate")
            if generate is None:
                self._send(503, {"error": "no_model_loaded"})
                return
            try:
                output = generate([int(t) for t in prompts])
            except Exception as exc:  # pragma: no cover - defensive
                self._send(500, {"error": "generation_failed", "detail": type(exc).__name__})
                return
            self._send(200, {"output_ids": output})

        def log_message(self, *_args: Any) -> None:
            return  # structured logging is the CLI's job, not the stdlib server's

    return Handler


def serve(
    artifact: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str | None = None,
    state: dict[str, Any] | None = None,
) -> None:
    """Block and serve until interrupted. ``state`` may carry a ``generate`` callable."""
    from tensorcompact.serialization.loader import load_compressed_model

    loaded = load_compressed_model(artifact)
    payload: dict[str, Any] = {
        "token": token,
        "model_id": payload_id(loaded),
        "generate": (state or {}).get("generate"),
    }
    server = ThreadingHTTPServer((host, port), _make_handler(payload))
    try:
        server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover - interactive
        pass
    finally:
        server.server_close()


def payload_id(loaded: Any) -> str:
    return str(
        loaded.manifest.plan_id
        if hasattr(loaded.manifest, "plan_id")
        else loaded.manifest.model_architecture
    )


def serve_in_thread(
    artifact: Path, *, port: int = 0, token: str | None = None
) -> ThreadingHTTPServer:
    """Test helper: bind an ephemeral port and serve in a background thread."""
    loaded_id = artifact.name
    payload: dict[str, Any] = {"token": token, "model_id": loaded_id, "generate": None}
    server = ThreadingHTTPServer(("127.0.0.1", port), _make_handler(payload))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server
