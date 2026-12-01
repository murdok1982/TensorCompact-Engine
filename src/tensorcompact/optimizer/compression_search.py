"""Candidate generation for per-layer compression choices (SPEC §3 F-11)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tensorcompact.math.shape_optimizer import TensorShape, search
from tensorcompact.optimizer.policy_engine import LayerCost, layer_cost
from tensorcompact.profiler.sensitivity_report import Curve, SensitivityReport


@dataclass(frozen=True)
class LayerOption:
    """One admissible (shape, rank) choice for a layer, with measured quality cost."""

    layer: str
    shape: TensorShape
    rank: int
    cost: LayerCost
    delta_ppl: float
    weighted_error: float | None
    relative_error: float

    @property
    def reduction(self) -> float:
        return self.cost.reduction

    def quality_penalty(self, *, floor: float = 1e-3) -> float:
        return max(self.delta_ppl, floor)

    def to_json(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "order": self.shape.order,
            "out_factors": list(self.shape.out_factors),
            "in_factors": list(self.shape.in_factors),
            "rank": self.rank,
            "params": self.cost.params,
            "reduction": self.reduction,
            "delta_ppl": self.delta_ppl,
            "weighted_error": self.weighted_error,
            "relative_error": self.relative_error,
            "peak_bytes": self.cost.peak_bytes,
        }


def options_for_curve(
    curve: Curve,
    *,
    orders: tuple[int, ...] = (2, 3),
    batch_tokens: int = 1,
    bytes_per_element: int = 4,
) -> list[LayerOption]:
    """Build one option per probed rank, using the measured delta for that rank."""
    out_features, in_features = curve.source_shape
    options: list[LayerOption] = []
    for probe in curve.probes:
        if probe.delta_ppl is None:
            continue
        shape = search(
            out_features,
            in_features,
            orders=orders,
            max_rank=probe.rank,
        ).selected.shape
        cost = layer_cost(
            shape,
            dense_params=out_features * in_features,
            max_rank=probe.rank,
            batch_tokens=batch_tokens,
            bytes_per_element=bytes_per_element,
        )
        options.append(
            LayerOption(
                layer=curve.layer,
                shape=shape,
                rank=probe.rank,
                cost=cost,
                delta_ppl=float(probe.delta_ppl),
                weighted_error=probe.weighted_error,
                relative_error=probe.relative_error,
            )
        )
    options.sort(key=lambda o: (o.rank, o.cost.params))
    return options


def build_option_map(
    report: SensitivityReport,
    *,
    orders: tuple[int, ...] = (2, 3),
    batch_tokens: int = 1,
    bytes_per_element: int = 4,
) -> dict[str, list[LayerOption]]:
    mapping: dict[str, list[LayerOption]] = {}
    for curve in report.curves:
        options = options_for_curve(
            curve,
            orders=orders,
            batch_tokens=batch_tokens,
            bytes_per_element=bytes_per_element,
        )
        if options:
            mapping[curve.layer] = options
    return mapping


def candidate_count(option_map: dict[str, list[LayerOption]]) -> int:
    total = 1
    for options in option_map.values():
        total *= max(len(options) + 1, 1)
    return total
