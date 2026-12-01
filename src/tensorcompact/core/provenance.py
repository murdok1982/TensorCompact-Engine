"""Hash, fingerprint and provenance helpers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

from tensorcompact import __version__


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, *, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    """Digest of a tensor's *contents* (dtype + shape + bytes, device-independent)."""
    h = hashlib.sha256()
    h.update(str(t.dtype).encode())
    h.update(str(tuple(t.shape)).encode())
    h.update(t.detach().to("cpu").contiguous().numpy().tobytes())
    return h.hexdigest()


def sha256_tensors(tensors: Iterable[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(sha256_tensor(t).encode())
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_bytes(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()
    )


def short_hash(obj: Any, length: int = 8) -> str:
    return sha256_json(obj)[:length]


def environment_fingerprint() -> dict[str, Any]:
    """Everything needed to judge whether two runs are comparable."""
    return {
        "tensorcompact": __version__,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": _safe_version("numpy"),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "deterministic": bool(torch.are_deterministic_algorithms_enabled()),
    }


def _safe_version(name: str) -> str | None:
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", None)
    except Exception:  # pragma: no cover - optional module
        return None
