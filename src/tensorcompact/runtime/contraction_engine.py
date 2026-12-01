"""Runtime contraction facade (chunked, budget-aware) — re-exports the math engine."""

from __future__ import annotations

from typing import Any

import torch

from tensorcompact.core.types import Backend
from tensorcompact.math.contraction_engine import (
    capabilities,
    contract,
    estimate_paths,
    resolve_backend,
    select_path,
)
from tensorcompact.math.tensorize import TensorShape


def contract_chunked(
    x: torch.Tensor,
    cores: list[torch.Tensor],
    shape: TensorShape,
    *,
    backend: Backend | str = Backend.EAGER,
    strict: bool = True,
    temp_budget_bytes: int | None = None,
) -> torch.Tensor:
    """Contract with a chunk size derived from the temporary-memory budget."""
    batch = int(x.reshape(-1, x.shape[-1]).shape[0])
    ranks = (*(int(c.shape[0]) for c in cores), 1)
    paths = estimate_paths(
        shape,
        ranks,
        batch_tokens=batch,
        temp_budget_bytes=temp_budget_bytes,
        bytes_per_element=x.element_size(),
    )
    path = select_path(paths)
    return contract(x, cores, shape, backend=backend, strict=strict, chunk_tokens=path.chunk_tokens)


def describe() -> dict[str, Any]:
    return {name: cap.__dict__ for name, cap in capabilities().items()}


__all__ = ["contract_chunked", "describe", "estimate_paths", "resolve_backend", "select_path"]
