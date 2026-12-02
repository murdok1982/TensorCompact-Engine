"""Constraint-satisfying per-layer allocation (SPEC §3 F-11, AC-091/094/095)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tensorcompact.core.errors import InfeasiblePlanError
from tensorcompact.core.types import Objective
from tensorcompact.optimizer.compression_search import LayerOption
from tensorcompact.optimizer.pareto_optimizer import Point, pareto_front, select
from tensorcompact.optimizer.plan import (
    CompressionPlan,
    LayerEstimates,
    LayerPlan,
    PlanSummary,
    PrecisionPlan,
    Provenance,
    RankPlan,
    Target,
)
from tensorcompact.optimizer.policy_engine import profile_for


@dataclass
class Allocation:
    plan: CompressionPlan
    binding_constraint: str | None
    feasible: bool
    frontier: list[Point]

    def to_json(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan.plan_id,
            "feasible": self.feasible,
            "binding_constraint": self.binding_constraint,
            "parameter_reduction": self.plan.summary.parameter_reduction,
            "frontier_size": len(self.frontier),
        }


def _skip_plan(layer: str, options: list[LayerOption], reason: str) -> LayerPlan:
    dense_params = options[0].shape.logical_out * options[0].shape.logical_in
    return LayerPlan(
        name=layer,
        action="skip",
        reason=reason,
        precision=PrecisionPlan(storage="fp32"),
        estimates=LayerEstimates(params=dense_params, peak_temp_bytes=0),
    )


def _compress_plan(option: LayerOption, *, storage: str = "bf16") -> LayerPlan:
    shape = option.shape
    return LayerPlan(
        name=option.layer,
        action="compress",
        method="activation_aware_mpo",
        order=shape.order,
        out_factors=list(shape.out_factors),
        in_factors=list(shape.in_factors),
        rank=RankPlan(
            policy="fixed", internal_ranks=list(option.cost.ranks[1:-1]), max_rank=option.rank
        ),
        precision=PrecisionPlan(storage=storage),  # type: ignore[arg-type]
        estimates=LayerEstimates(
            params=option.cost.params,
            weighted_error=option.weighted_error,
            relative_error=option.relative_error,
            peak_temp_bytes=option.cost.peak_bytes,
        ),
    )


def _totals(layers: list[LayerPlan], option_map: dict[str, list[LayerOption]]) -> tuple[int, int]:
    before = 0
    after = 0
    for layer_plan in layers:
        options = option_map[layer_plan.name]
        dense = options[0].shape.logical_out * options[0].shape.logical_in
        before += dense
        after += layer_plan.estimates.params
    return before, after


def allocate(
    option_map: dict[str, list[LayerOption]],
    *,
    target_reduction: float = 0.5,
    max_delta_ppl: float | None = 0.1,
    objective: Objective = Objective.BALANCED,
    seed: int = 0,
    sensitivity_sha256: str = "",
    hardware_fingerprint: str = "",
    max_vram_gb: float | None = None,
    max_ram_gb: float | None = None,
    storage: str = "bf16",
) -> Allocation:
    """Greedy allocation, escalating the per-layer quality budget if needed.

    Deterministic: ties are broken by layer name, never by dict iteration order.
    """
    profile = profile_for(objective)
    budget = max_delta_ppl if max_delta_ppl is not None else profile.max_delta_ppl
    names = sorted(option_map)
    frontier: list[Point] = []

    def build(delta_budget: float | None) -> list[LayerPlan]:
        plans: list[LayerPlan] = []
        for name in names:
            options = option_map[name]
            admissible = [o for o in options if delta_budget is None or o.delta_ppl <= delta_budget]
            if not admissible:
                plans.append(_skip_plan(name, options, "quality_budget_exceeded"))
                continue
            # Maximise reduction; ties -> smaller params; then lower measured delta.
            best = max(
                admissible,
                key=lambda o: (round(o.reduction, 12), -o.cost.params, -o.delta_ppl),
            )
            plans.append(_compress_plan(best, storage=storage))
            frontier.append(
                Point(
                    key=f"{name}:{best.rank}",
                    quality_cost=best.delta_ppl,
                    memory_cost=float(best.cost.peak_bytes),
                    latency_cost=float(best.cost.flops),
                    params=best.cost.params,
                )
            )
        return plans

    layers = build(budget)
    before, after = _totals(layers, option_map)
    reduction = 1.0 - after / before if before else 0.0

    binding: str | None = None
    attempts = 0
    while reduction < target_reduction and attempts < 6:
        attempts += 1
        budget = (budget or 0.0) * 2.0 + 1e-3 if budget is not None else None
        layers = build(budget)
        before, after = _totals(layers, option_map)
        reduction = 1.0 - after / before if before else 0.0
        binding = "max_perplexity_delta"

    if reduction < target_reduction:
        raise InfeasiblePlanError(
            f"target parameter reduction {target_reduction:.2%} is unreachable",
            hint="Lower --target-reduction or allow a larger perplexity delta.",
            context={
                "target": target_reduction,
                "best_achievable": reduction,
                "binding_constraint": binding or "candidate_space",
            },
        )

    # Memory constraints are checked against the plan's own estimates.
    peak_bytes = max((lp.estimates.peak_temp_bytes for lp in layers), default=0)
    if max_ram_gb is not None and peak_bytes > max_ram_gb * 1024**3:
        raise InfeasiblePlanError(
            "per-layer peak temporary memory exceeds the RAM budget",
            context={"required_bytes": peak_bytes, "budget_bytes": int(max_ram_gb * 1024**3)},
        )
    if max_vram_gb is not None and peak_bytes > max_vram_gb * 1024**3:
        raise InfeasiblePlanError(
            "per-layer peak temporary memory exceeds the VRAM budget",
            context={"required_bytes": peak_bytes, "budget_bytes": int(max_vram_gb * 1024**3)},
        )

    summary = PlanSummary(
        parameter_reduction=reduction,
        # bf16 storage halves the bytes of an fp32 source for the retained params.
        serialized_size_reduction=1.0 - (after * 2) / (before * 4) if before else 0.0,
        peak_memory_reduction=max(0.0, 1.0 - after / before) if before else 0.0,
        skipped_layers=[lp.name for lp in layers if lp.action == "skip"],
        binding_constraint=binding,
        total_params_before=before,
        total_params_after=after,
    )

    plan = CompressionPlan(
        seed=seed,
        target=Target(
            parameter_reduction=target_reduction,
            max_perplexity_delta=max_delta_ppl,
            max_vram_gb=max_vram_gb,
            max_ram_gb=max_ram_gb,
            objective=objective.value,
        ),
        layers=layers,
        summary=summary,
        provenance=Provenance(
            sensitivity_report_sha256=sensitivity_sha256,
            algorithm="greedy-marginal-error-v1",
            candidate_count=sum(len(v) for v in option_map.values()),
            seed=seed,
            hardware_fingerprint=hardware_fingerprint,
            objective_profile=profile.to_json(),
        ),
    ).finalise()

    unique_front = pareto_front(frontier)
    return Allocation(plan=plan, binding_constraint=binding, feasible=True, frontier=unique_front)


def choose_from_frontier(
    frontier: list[Point], weights: tuple[float, float, float]
) -> Point | None:
    return select(frontier, weights) if frontier else None
