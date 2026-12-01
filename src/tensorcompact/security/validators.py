"""Strict validators for artifact-adjacent input (SECURITY_AUDIT §2.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tensorcompact.core.errors import ManifestSchemaError

MAX_HEADER_BYTES = 100 * 1024 * 1024
EXECUTABLE_SUFFIXES = {".pth", ".so", ".dylib", ".dll", ".pyd", ".py", ".pyc", ".sh"}
SUSPICIOUS_NAMES = {"__init__.py", "setup.py", "conftest.py"}


def reject_non_finite(value: Any, *, path: str = "$") -> None:
    """Recursively reject NaN/Infinity in metadata."""
    import math

    if isinstance(value, float) and not math.isfinite(value):
        raise ManifestSchemaError(f"non-finite number at {path}")
    if isinstance(value, dict):
        for k, v in value.items():
            reject_non_finite(v, path=f"{path}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            reject_non_finite(v, path=f"{path}[{i}]")


def scan_artifact_root(root: Path) -> list[str]:
    """Return suspicious entries that must block loading (AC-188)."""
    findings: list[str] = []
    if not root.is_dir():
        raise ManifestSchemaError(f"artifact root is not a directory: {root}")
    for entry in sorted(root.rglob("*")):
        if entry.is_symlink():
            findings.append(f"symlink:{entry.relative_to(root)}")
            continue
        if entry.is_file():
            suffix = entry.suffix.lower()
            if suffix in EXECUTABLE_SUFFIXES:
                findings.append(f"executable:{entry.relative_to(root)}")
            elif entry.name in SUSPICIOUS_NAMES:
                findings.append(f"module:{entry.relative_to(root)}")
    return findings


def load_json_limited(path: Path, *, max_bytes: int = 16 * 1024 * 1024) -> Any:
    from tensorcompact.core.io import read_json_strict

    data = read_json_strict(path, max_bytes=max_bytes)
    reject_non_finite(data)
    return data


def require_keys(obj: dict[str, Any], required: tuple[str, ...], *, where: str) -> None:
    missing = [k for k in required if k not in obj]
    if missing:
        raise ManifestSchemaError(f"{where}: missing required keys {missing}")
    extra = [k for k in obj if k not in required]
    if extra:
        raise ManifestSchemaError(f"{where}: unexpected keys {extra}")


def dumps_canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
