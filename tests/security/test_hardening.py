"""Import-graph law, offline enforcement and parser hardening (AC-146, AC-175, AC-181, AC-183)."""

from __future__ import annotations

import ast
import json
import socket
from pathlib import Path

import pytest

from tensorcompact.core.errors import ManifestSchemaError, OfflineViolationError
from tensorcompact.security.offline_guard import install, offline_mode, uninstall

SRC = Path(__file__).resolve().parents[2] / "src" / "tensorcompact"
FORBIDDEN_IN_RUNTIME = ("surgeon", "optimizer", "healing", "serialization")
HTTP_CLIENTS = {"requests", "httpx", "aiohttp", "urllib3", "urllib.request"}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


@pytest.mark.unit
def test_runtime_does_not_import_compression_pipeline() -> None:
    problems: list[str] = []
    for path in (SRC / "runtime").glob("*.py"):
        for module in _imports(path):
            if any(f"tensorcompact.{forbidden}" in module for forbidden in FORBIDDEN_IN_RUNTIME):
                problems.append(f"{path.name}: {module}")
    assert not problems, problems


@pytest.mark.unit
def test_no_http_clients_anywhere() -> None:
    problems: list[str] = []
    for path in SRC.rglob("*.py"):
        for module in _imports(path):
            root = module.split(".")[0]
            if module in HTTP_CLIENTS or root in {"requests", "httpx", "aiohttp"}:
                problems.append(f"{path.relative_to(SRC)}: {module}")
    assert not problems, problems


@pytest.mark.unit
def test_math_does_not_import_orchestration() -> None:
    problems: list[str] = []
    for path in (SRC / "math").rglob("*.py"):
        for module in _imports(path):
            if any(
                f"tensorcompact.{m}" in module
                for m in ("profiler", "optimizer", "surgeon", "healing", "runtime")
            ):
                problems.append(f"{path.name}: {module}")
    assert not problems, problems


@pytest.mark.security
def test_offline_guard_blocks_external_connections() -> None:
    uninstall()
    with offline_mode(True), pytest.raises(OfflineViolationError):
        socket.create_connection(("93.184.216.34", 80), timeout=0.1)
    uninstall()


@pytest.mark.security
def test_offline_guard_allows_loopback() -> None:
    uninstall()
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    install()
    try:
        client = socket.socket()
        client.settimeout(1.0)
        client.connect(("127.0.0.1", port))  # must not raise
        client.close()
    finally:
        uninstall()
        server.close()


@pytest.mark.security
def test_yaml_python_object_rejected(tmp_path: Path) -> None:
    from tensorcompact.core.config import CompressionConfig, load_config

    payload = tmp_path / "evil.yaml"
    payload.write_text("!!python/object/apply:os.system ['echo pwned']\n", encoding="utf-8")
    with pytest.raises(Exception) as excinfo:
        load_config(payload, CompressionConfig)
    assert "python" in str(excinfo.value).lower() or "invalid" in str(excinfo.value).lower()


@pytest.mark.security
def test_json_nan_rejected(tmp_path: Path) -> None:
    from tensorcompact.core.io import read_json_strict

    path = tmp_path / "nan.json"
    path.write_text('{"value": NaN}')
    with pytest.raises(ValueError):
        read_json_strict(path)


@pytest.mark.security
def test_json_duplicate_keys_rejected(tmp_path: Path) -> None:
    from tensorcompact.core.io import read_json_strict

    path = tmp_path / "dup.json"
    path.write_text('{"a": 1, "a": 2}')
    with pytest.raises(ValueError):
        read_json_strict(path)


@pytest.mark.security
def test_json_size_limit(tmp_path: Path) -> None:
    from tensorcompact.core.io import read_json_strict

    path = tmp_path / "big.json"
    path.write_text(json.dumps({"x": "a" * 5000}))
    with pytest.raises(ValueError):
        read_json_strict(path, max_bytes=100)


@pytest.mark.security
def test_non_finite_values_in_manifest_rejected() -> None:
    from tensorcompact.security.validators import reject_non_finite

    with pytest.raises(ManifestSchemaError):
        reject_non_finite({"a": float("nan")})
    with pytest.raises(ManifestSchemaError):
        reject_non_finite({"a": [1.0, float("inf")]})
