"""Filesystem safety: path containment, atomic writes, private temp dirs.

Everything that touches a user-supplied path goes through this module, so the
path-traversal guarantees of ``SECURITY_AUDIT.md §2.2`` have exactly one
implementation to audit.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from tensorcompact.core.errors import UnsafePathError

MAX_JSON_BYTES = 16 * 1024 * 1024


def resolve_within(root: Path, candidate: str | Path) -> Path:
    """Resolve ``candidate`` and assert it stays inside ``root``.

    The check happens *after* symlink resolution; ``..`` segments, absolute
    paths and NUL bytes are rejected before any stat/open call.
    """
    root = root.resolve()
    raw = str(candidate)
    if "\x00" in raw:
        raise UnsafePathError("path contains a NUL byte")
    as_path = Path(raw)
    if as_path.is_absolute():
        raise UnsafePathError(f"absolute path is not allowed inside an artifact: {raw}")
    if any(part == ".." for part in as_path.parts):
        raise UnsafePathError(f"path traversal is not allowed: {raw}")
    target = (root / as_path).resolve()
    if target != root and root not in target.parents:
        raise UnsafePathError(f"path escapes the artifact root: {raw}")
    return target


def atomic_write_bytes(path: Path, data: bytes, *, mode: int = 0o600) -> None:
    """Write via a temp file in the same directory, fsync, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp_path = Path(tmp)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_bytes(
        path,
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False).encode("utf-8"),
    )


def read_json_strict(path: Path, *, max_bytes: int = MAX_JSON_BYTES) -> Any:
    """Parse JSON with size, duplicate-key and non-finite rejection."""
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"{path.name}: {size} bytes exceeds the {max_bytes} byte limit")

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"{path.name}: non-finite JSON constant '{token}' is not allowed")

    def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        seen: dict[str, Any] = {}
        for key, value in pairs:
            if key in seen:
                raise ValueError(f"{path.name}: duplicate JSON key '{key}'")
            seen[key] = value
        return seen

    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicates,
        )
    except RecursionError as exc:
        raise ValueError(f"{path.name}: JSON nesting exceeds the parser depth limit") from exc


@contextlib.contextmanager
def private_tmpdir(root: Path, prefix: str = "tmp-") -> Iterator[Path]:
    """Create ``root/.tmp/<prefix>****`` with 0700, always cleaned up."""
    base = root / ".tmp"
    base.mkdir(parents=True, exist_ok=True)
    os.chmod(base, 0o700)
    tmp = Path(tempfile.mkdtemp(prefix=prefix, dir=base))
    os.chmod(tmp, 0o700)
    try:
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class AtomicDirectory:
    """Context manager producing a directory that appears atomically on success.

    Used for artifacts: write everything into ``<target>.tmp-<pid>`` then
    ``os.replace``. A crash leaves the previous artifact untouched (AC-107).
    """

    def __init__(self, target: Path) -> None:
        self.target = target
        self.staging = target.with_name(f"{target.name}.tmp-{os.getpid()}")

    def __enter__(self) -> Path:
        if self.staging.exists():
            shutil.rmtree(self.staging)
        self.staging.mkdir(parents=True, exist_ok=False)
        os.chmod(self.staging, 0o700)
        return self.staging

    def __exit__(self, exc_type: object, exc: object, tb: object) -> Literal[False]:
        if exc_type is None:
            if self.target.exists():
                shutil.rmtree(self.target)
            os.replace(self.staging, self.target)
        else:
            shutil.rmtree(self.staging, ignore_errors=True)
        return False
