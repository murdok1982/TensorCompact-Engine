"""Kernel registry: what is actually implemented versus merely declared."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from tensorcompact.core.types import Capability


@dataclass(frozen=True)
class KernelInfo:
    name: str
    backend: str
    available: bool
    reason: str | None
    verified_on: str = "not_verified"

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "backend": self.backend,
            "available": self.available,
            "reason": self.reason,
            "verified_on": self.verified_on,
        }


KERNELS: dict[str, KernelInfo] = {
    "eager_site_contraction": KernelInfo(
        name="eager_site_contraction",
        backend="torch.einsum",
        available=True,
        reason=None,
        verified_on="cpu",
    ),
    "compiled_site_contraction": KernelInfo(
        name="compiled_site_contraction",
        backend="torch.compile",
        available=hasattr(torch, "compile"),
        reason=None if hasattr(torch, "compile") else "torch_compile_missing",
        verified_on="cpu_smoke",
    ),
    "triton_site_contraction": KernelInfo(
        name="triton_site_contraction",
        backend="triton",
        available=False,
        reason="no_gpu_runner_has_verified_it",
        verified_on="not_verified",
    ),
}


def capability(name: str) -> Capability:
    info = KERNELS[name]
    return Capability(name=name, available=info.available, reason=info.reason)


def listing() -> list[dict[str, Any]]:
    return [info.to_json() for info in KERNELS.values()]


def require_backend_equivalence(tolerance: float = 1e-5) -> dict[str, Any]:
    """Document the tolerance a kernel must meet before it may be enabled."""
    return {
        "tolerance": tolerance,
        "rule": "A kernel must match the eager reference before any timing is reported.",
        "blocked": [k for k, v in KERNELS.items() if not v.available],
    }
