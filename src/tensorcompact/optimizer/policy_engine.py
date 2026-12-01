"""Objective profiles and the per-layer cost model (SPEC §3 F-11)."""

from __future__ import annotations

from dataclasses import dataclass

from tensorcompact.core.types import Objective
from tensorcompact.math.shape_optimizer import (
    CostModel,
    TensorShape,
    achievable_rank,
    estimate_costs,
)


@dataclass(frozen=True)
class Profile:
    name: str
    max_delta_ppl: float | None
    cost: CostModel
    target_reduction: float

    def to_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "max_delta_ppl": self.max_delta_ppl,
            "target_reduction": self.target_reduction,
            "weights": {
                "params": self.cost.weight_params,
                "flops": self.cost.weight_flops,
                "peak": self.cost.weight_peak,
                "padding": self.cost.weight_padding,
                "capacity": self.cost.weight_rank_capacity,
            },
        }


PROFILES: dict[Objective, Profile] = {
    Objective.QUALITY: Profile(
        "quality", 0.01, CostModel(weight_params=0.3, weight_flops=0.0, weight_peak=0.0), 0.30
    ),
    Objective.COMPRESSION: Profile(
        "compression", 0.15, CostModel(weight_params=4.0, weight_flops=0.0, weight_peak=0.0), 0.75
    ),
    Objective.SPEED: Profile(
        "speed", 0.05, CostModel(weight_params=0.2, weight_flops=4.0, weight_peak=0.2), 0.45
    ),
    Objective.MEMORY: Profile(
        "memory", 0.08, CostModel(weight_params=2.0, weight_flops=0.0, weight_peak=3.0), 0.65
    ),
    Objective.BALANCED: Profile(
        "balanced", 0.05, CostModel(weight_params=1.0, weight_flops=0.5, weight_peak=0.8), 0.55
    ),
}


def profile_for(objective: Objective | str) -> Profile:
    key = Objective(objective) if not isinstance(objective, Objective) else objective
    return PROFILES[key]


@dataclass(frozen=True)
class LayerCost:
    """Estimated cost of one candidate compression for a layer."""

    params: int
    peak_bytes: int
    flops: int
    ranks: tuple[int, ...]
    reduction: float


def layer_cost(
    shape: TensorShape,
    *,
    dense_params: int,
    max_rank: int,
    batch_tokens: int,
    bytes_per_element: int,
) -> LayerCost:
    params, flops, peak, ranks = estimate_costs(
        shape,
        max_rank=max_rank,
        batch_tokens=batch_tokens,
        bytes_per_element=bytes_per_element,
    )
    return LayerCost(
        params=params,
        peak_bytes=peak,
        flops=flops,
        ranks=ranks,
        reduction=1.0 - params / dense_params if dense_params else 0.0,
    )


def capacity(shape: TensorShape) -> int:
    return achievable_rank(shape)
