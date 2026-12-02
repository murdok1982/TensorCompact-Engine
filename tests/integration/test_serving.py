"""Serving performs genuine autoregressive inference (Phase 0 repair).

The endpoint must return tokens produced by the loaded artifact, not a canned
response, and must fail closed when no base model is available.
"""

from __future__ import annotations

import http.client
import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from tensorcompact.core.errors import ConfigValidationError
from tensorcompact.runtime.serving import serve, serve_in_thread
from tensorcompact.serialization.loader import load_compressed_model

TOKEN = "test-token"


@pytest.fixture
def server_port(  # type: ignore[no-untyped-def]
    compressed_artifact,
    tiny_saved_model,
) -> Iterator[int]:
    artifact, _result = compressed_artifact
    server = serve_in_thread(
        load_compressed_model(artifact), base_model=tiny_saved_model, token=TOKEN
    )
    try:
        yield int(server.server_address[1])
    finally:
        server.shutdown()
        server.server_close()


def _request(
    port: int,
    payload: dict | None,
    *,
    method: str = "POST",
    path: str = "/generate",
    token: str | None = TOKEN,
    content_type: str | None = "application/json",
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    headers: dict[str, str] = dict(extra_headers or {})
    if content_type is not None:
        headers["Content-Type"] = content_type
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = None if payload is None else json.dumps(payload)
    connection.request(method, path, body=body, headers=headers)
    response = connection.getresponse()
    raw = response.read()
    connection.close()
    return response.status, json.loads(raw)


@pytest.mark.integration
def test_generate_returns_real_tokens(server_port: int) -> None:
    status, payload = _request(server_port, {"input_ids": [1, 2, 3], "max_new_tokens": 2})
    assert status == 200
    assert payload["prompt_tokens"] == 3
    assert payload["generated_tokens"] == 2
    assert len(payload["output_ids"]) == 5
    assert all(isinstance(token, int) and 0 <= token < 64 for token in payload["output_ids"])


@pytest.mark.integration
def test_generation_is_deterministic(server_port: int) -> None:
    first = _request(server_port, {"input_ids": [4, 5], "max_new_tokens": 3})
    second = _request(server_port, {"input_ids": [4, 5], "max_new_tokens": 3})
    assert first == second


@pytest.mark.integration
def test_generate_requires_bearer_token(server_port: int) -> None:
    status, payload = _request(server_port, {"input_ids": [1]}, token=None)
    assert status == 401
    assert payload["error"] == "unauthorised"


@pytest.mark.integration
def test_health_endpoint(server_port: int) -> None:
    status, payload = _request(server_port, None, method="GET", path="/health")
    assert status == 200
    assert payload["status"] == "ok"


@pytest.mark.integration
def test_health_requires_token(server_port: int) -> None:
    status, payload = _request(server_port, None, method="GET", path="/health", token=None)
    assert status == 401
    assert payload["error"] == "unauthorised"


@pytest.mark.integration
def test_content_type_is_required(server_port: int) -> None:
    status, payload = _request(server_port, {"input_ids": [1]}, content_type="text/plain")
    assert status == 415
    assert payload["error"] == "content_type_must_be_application_json"


@pytest.mark.integration
@pytest.mark.parametrize(
    "extra_headers",
    [
        {"Origin": "https://evil.example"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Host": "evil.example"},
    ],
)
def test_cross_origin_and_dns_rebinding_refused(
    server_port: int, extra_headers: dict[str, str]
) -> None:
    status, payload = _request(server_port, {"input_ids": [1]}, extra_headers=extra_headers)
    assert status == 403
    assert payload["error"] == "cross_origin_request_refused"


@pytest.mark.integration
def test_prompt_length_is_capped(server_port: int) -> None:
    status, payload = _request(server_port, {"input_ids": [1] * 5000})
    assert status == 422
    assert "limited" in payload["error"]


@pytest.mark.integration
def test_boolean_token_ids_are_rejected(server_port: int) -> None:
    status, payload = _request(server_port, {"input_ids": [True, 2]})
    assert status == 422


@pytest.mark.integration
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"input_ids": []},
        {"input_ids": [-1]},
        {"input_ids": [1], "max_new_tokens": 0},
        {"input_ids": [1], "max_new_tokens": 10_000},
    ],
)
def test_invalid_requests_are_rejected(server_port: int, payload: dict) -> None:
    status, _body = _request(server_port, payload)
    assert status == 422


@pytest.mark.unit
def test_serve_refuses_without_base_model(tmp_path: Path, compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, _result = compressed_artifact
    with pytest.raises(ConfigValidationError):
        serve(load_compressed_model(artifact))


@pytest.mark.integration
def test_cli_serve_requires_base_model(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    from typer.testing import CliRunner

    from tensorcompact.cli import app

    artifact, _result = compressed_artifact
    result = CliRunner().invoke(app, ["serve", "--model", str(artifact)])
    assert result.exit_code == 2, result.output
