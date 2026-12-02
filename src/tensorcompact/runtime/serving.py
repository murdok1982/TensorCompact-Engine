"""Loopback-only local serving with genuine generation (no cloud, no telemetry).

Deliberately minimal and dependency-free: stdlib ``http.server``, a bearer token
when bound to a non-loopback interface, request-size limits and one JSON
endpoint. The endpoint performs real autoregressive inference on the loaded
artifact grafted onto its base model; it never returns a fabricated response.
This is a local convenience server, not a multi-tenant API.
"""

from __future__ import annotations

import hmac
import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from tensorcompact.core.errors import ConfigValidationError

MAX_BODY_BYTES = 64 * 1024
MAX_NEW_TOKENS_LIMIT = 512
MAX_PROMPT_TOKENS = 4096
MAX_CONCURRENT_REQUESTS = 4
DEFAULT_MAX_NEW_TOKENS = 16
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

GenerateFn = Callable[[list[int], int], list[int]]


def _make_handler(state: dict[str, Any]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "TensorCompactLocal/0.2"
        sys_version = ""
        protocol_version = "HTTP/1.1"
        timeout = 30

        def _authorised(self) -> bool:
            token = state.get("token")
            if not token:
                return True
            header = self.headers.get("Authorization", "")
            return hmac.compare_digest(header, f"Bearer {token}")

        def _request_origin_ok(self) -> bool:
            """Reject cross-origin/browser requests and DNS-rebinding hostnames."""
            host = (self.headers.get("Host") or "").lower()
            if host:
                hostname = host.rsplit(":", 1)[0].strip("[]")
                if hostname not in LOOPBACK_HOSTS:
                    return False
            origin = self.headers.get("Origin")
            if origin:
                from urllib.parse import urlparse

                if urlparse(origin).hostname not in LOOPBACK_HOSTS:
                    return False
            fetch_site = self.headers.get("Sec-Fetch-Site")
            return not fetch_site or fetch_site in {"same-origin", "none"}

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
                if not self._authorised():
                    self._send(401, {"error": "unauthorised"})
                    return
                self._send(200, {"status": "ok"})
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if not self._authorised():
                self._send(401, {"error": "unauthorised"})
                return
            if self.path != "/generate":
                self._send(404, {"error": "not_found"})
                return
            if not self._request_origin_ok():
                self._send(403, {"error": "cross_origin_request_refused"})
                return
            content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if content_type != "application/json":
                self._send(415, {"error": "content_type_must_be_application_json"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send(400, {"error": "invalid_content_length"})
                return
            if length <= 0:
                self._send(400, {"error": "empty_body"})
                return
            if length > MAX_BODY_BYTES:
                self._send(413, {"error": "body_too_large", "limit": MAX_BODY_BYTES})
                return
            try:
                request = json.loads(self.rfile.read(length))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._send(400, {"error": "invalid_json"})
                return
            if not isinstance(request, dict):
                self._send(422, {"error": "body must be a JSON object"})
                return
            prompts = request.get("input_ids")
            if not isinstance(prompts, list) or not prompts:
                self._send(422, {"error": "input_ids must be a non-empty list of token ids"})
                return
            if len(prompts) > MAX_PROMPT_TOKENS:
                self._send(
                    422,
                    {"error": f"input_ids is limited to {MAX_PROMPT_TOKENS} tokens"},
                )
                return
            if not all(
                isinstance(token, int) and not isinstance(token, bool) and token >= 0
                for token in prompts
            ):
                self._send(422, {"error": "input_ids must contain non-negative integers"})
                return
            max_new_tokens = request.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)
            if (
                not isinstance(max_new_tokens, int)
                or isinstance(max_new_tokens, bool)
                or not 1 <= max_new_tokens <= MAX_NEW_TOKENS_LIMIT
            ):
                self._send(
                    422,
                    {"error": f"max_new_tokens must be an integer in [1, {MAX_NEW_TOKENS_LIMIT}]"},
                )
                return
            generate = state.get("generate")
            if generate is None:
                self._send(503, {"error": "no_model_loaded"})
                return
            semaphore = state.get("semaphore")
            acquired = True
            if semaphore is not None:
                acquired = bool(semaphore.acquire(blocking=False))
                if not acquired:
                    self._send(429, {"error": "too_many_concurrent_requests"})
                    return
            try:
                output = generate([int(token) for token in prompts], max_new_tokens)
            except Exception as exc:  # pragma: no cover - defensive
                self._send(500, {"error": "generation_failed", "detail": type(exc).__name__})
                return
            finally:
                if semaphore is not None and acquired:
                    semaphore.release()
            self._send(
                200,
                {
                    "output_ids": output,
                    "prompt_tokens": len(prompts),
                    "generated_tokens": len(output) - len(prompts),
                },
            )

        def log_message(self, *_args: Any) -> None:
            return  # structured logging is the CLI's job, not the stdlib server's

    return Handler


def build_generator(
    artifact: Any,
    base_model: Path,
    *,
    device: str = "cpu",
    default_max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> tuple[GenerateFn, Any]:
    """Load the artifact, graft it onto ``base_model`` and return a generator.

    ``artifact`` may be a path or an already-validated ``LoadedModel`` so the
    caller does not load the same artifact twice. Returns ``(generate, runtime)``
    where ``generate(token_ids, n)`` appends ``n`` greedily decoded tokens.
    """
    from tensorcompact.core.config import GenerationConfig
    from tensorcompact.integrations.transformers_adapter import load_local_model
    from tensorcompact.runtime.execution_engine import build_runtime_model
    from tensorcompact.runtime.generation_engine import generate as generate_tokens

    base, _tokenizer, _config = load_local_model(base_model, device=device)
    runtime = build_runtime_model(artifact, base, device=device)

    def generate(token_ids: list[int], max_new_tokens: int = default_max_new_tokens) -> list[int]:
        config = GenerationConfig(max_new_tokens=max_new_tokens, greedy=True)
        output = generate_tokens(runtime.model, [token_ids], config)
        return list(output.sequences[0])

    return generate, runtime


def serve(
    artifact: Path,
    *,
    base_model: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str | None = None,
    device: str = "cpu",
    allow_remote: bool = False,
) -> None:
    """Block and serve until interrupted.

    A compressed artifact contains only the layers that were compressed, so a
    base model is mandatory: serving without it would answer every request with
    ``no_model_loaded``. Fail closed with an actionable error instead.
    """
    from tensorcompact.serialization.loader import load_compressed_model

    if host not in LOOPBACK_HOSTS and not (allow_remote and token):
        raise ConfigValidationError(
            "refusing to bind a non-loopback address without allow_remote and a token",
            hint="Use 127.0.0.1, or pass both allow_remote=True and a token.",
        )
    if base_model is None:
        raise ConfigValidationError(
            "serve requires --base-model: the artifact does not contain embeddings, "
            "norms or the output head",
            hint="Pass the same local model directory that was compressed.",
        )
    loaded = load_compressed_model(artifact)
    generate, runtime = build_generator(loaded, base_model, device=device)
    payload: dict[str, Any] = {
        "token": token,
        "model_id": payload_id(loaded),
        "generate": generate,
        "semaphore": threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS),
    }
    server = ThreadingHTTPServer((host, port), _make_handler(payload))
    try:
        server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover - interactive
        pass
    finally:
        server.server_close()
        del runtime


def payload_id(loaded: Any) -> str:
    return str(
        loaded.manifest.plan_id
        if hasattr(loaded.manifest, "plan_id")
        else loaded.manifest.model_architecture
    )


def serve_in_thread(
    artifact: Path,
    *,
    base_model: Path | None = None,
    generate: GenerateFn | None = None,
    port: int = 0,
    token: str | None = None,
) -> ThreadingHTTPServer:
    """Bind an ephemeral port and serve in a background thread (tests/tools)."""
    if generate is None:
        if base_model is None:
            raise ConfigValidationError(
                "serve_in_thread needs a base_model or an explicit generate callable"
            )
        generate, _runtime = build_generator(artifact, base_model)
    payload: dict[str, Any] = {
        "token": token,
        "model_id": artifact.name,
        "generate": generate,
        "semaphore": threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS),
    }
    server = ThreadingHTTPServer(("127.0.0.1", port), _make_handler(payload))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server
