"""Decomposer protocol, result container and registry (SPEC §3 F-06)."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch

from tensorcompact.core.errors import UnknownDecompositionError
from tensorcompact.core.registry import Registry
from tensorcompact.core.types import DecompositionResult

decomposers: Registry[Decomposer] = Registry("decomposer")


@runtime_checkable
class Decomposer(Protocol):
    """Every decomposition method exposes this surface."""

    name: str

    def fit(self, weight: torch.Tensor, **kwargs: Any) -> DecompositionResult: ...


def register(name: str):  # type: ignore[no-untyped-def]
    return decomposers.register(name)


def get(name: str) -> Decomposer:
    try:
        return decomposers.get(name)
    except Exception as exc:
        raise UnknownDecompositionError(
            f"unknown decomposition method '{name}'",
            hint=f"Available: {', '.join(decomposers.names())}",
            context={"requested": name, "available": decomposers.names()},
        ) from exc


def list_methods() -> list[str]:
    return decomposers.names()


def decompose(method: str, weight: torch.Tensor, **kwargs: Any) -> DecompositionResult:
    """Dispatch to a registered method."""
    return get(method).fit(weight, **kwargs)


__all__ = [
    "Decomposer",
    "DecompositionResult",
    "decompose",
    "decomposers",
    "get",
    "list_methods",
    "register",
]
