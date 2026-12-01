"""Optimizer-side cost model facade (re-exports the tensor math estimates)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tensorcompact.math.shape_optimizer import (
    CostModel,
    TensorShape,
    achievable_rank,
    estimate_costs,
    search,
)


@dataclass(frozen=True)
class LayerEstimate:
    params: int
    flops: int
    peak_bytes: int
    ranks: tuple[int, ...]
    source: str = "analytic"

    def to_json(self) -> dict[str, Any]:
        return {
            "params": self.params,
            "flops": self.flops,
            "peak_bytes": self.peak_bytes,
            "ranks": list(self.ranks),
            "source": self.source,
        }


def estimate_layer(
    shape: TensorShape,
    *,
    max_rank: int,
    batch_tokens: int = 1,
    bytes_per_element: int = 4,
) -> LayerEstimate:
    params, flops, peak, ranks = estimate_costs(
        shape,
        max_rank=max_rank,
        batch_tokens=batch_tokens,
        bytes_per_element=bytes_per_element,
    )
    return LayerEstimate(params=params, flops=flops, peak_bytes=peak, ranks=ranks)


def choose_shape(
    out_features: int,
    in_features: int,
    *,
    max_rank: int,
    orders: tuple[int, ...] = (2, 3),
    alignment: int = 1,
) -> TensorShape:
    return search(
        out_features,
        in_features,
        orders=orders,
        max_rank=max_rank,
        alignment=alignment,
    ).selected.shape


__all__ = [
    "CostModel",
    "LayerEstimate",
    "TensorShape",
    "achievable_rank",
    "choose_shape",
    "estimate_cost",
    "estimate_layer",
]


def estimate_cost(*args: Any, **kwargs: Any) -> LayerEstimate:
    return estimate_layer(*args, **kwargs)
