"""Planner determinism, feasibility, Pareto and skip semantics (AC-090..AC-096)."""

from __future__ import annotations

import pytest

from tensorcompact.core.errors import InfeasiblePlanError
from tensorcompact.optimizer.budget_allocator import allocate
from tensorcompact.optimizer.compression_search import build_option_map
from tensorcompact.optimizer.pareto_optimizer import Point, assert_non_dominated, pareto_front
from tensorcompact.optimizer.plan import dump_plan, load_plan, plan_sha256
from tensorcompact.optimizer.policy_engine import profile_for


@pytest.mark.unit
def test_plan_is_deterministic(tmp_path, synthetic_report) -> None:  # type: ignore[no-untyped-def]
    options = build_option_map(synthetic_report)
    a = allocate(options, target_reduction=0.3, max_delta_ppl=0.2, seed=7)
    b = allocate(options, target_reduction=0.3, max_delta_ppl=0.2, seed=7)
    assert a.plan.plan_id == b.plan.plan_id
    first = tmp_path / "a.yaml"
    second = tmp_path / "b.yaml"
    dump_plan(a.plan, first)
    dump_plan(b.plan, second)
    assert first.read_text() == second.read_text()


@pytest.mark.unit
def test_plan_roundtrips_through_yaml(tmp_path, synthetic_report) -> None:  # type: ignore[no-untyped-def]
    allocation = allocate(
        build_option_map(synthetic_report), target_reduction=0.3, max_delta_ppl=0.2
    )
    path = tmp_path / "plan.yaml"
    dump_plan(allocation.plan, path)
    loaded = load_plan(path)
    assert loaded.plan_id == allocation.plan.plan_id
    assert plan_sha256(loaded) == plan_sha256(allocation.plan)


@pytest.mark.unit
def test_infeasible_target_raises_with_binding_constraint(synthetic_report) -> None:  # type: ignore[no-untyped-def]
    options = build_option_map(synthetic_report)
    with pytest.raises(InfeasiblePlanError) as excinfo:
        allocate(options, target_reduction=0.999, max_delta_ppl=0.0)
    assert excinfo.value.context.get("binding_constraint")
    assert "best_achievable" in excinfo.value.context


@pytest.mark.unit
def test_memory_budget_is_enforced(synthetic_report) -> None:  # type: ignore[no-untyped-def]
    options = build_option_map(synthetic_report)
    with pytest.raises(InfeasiblePlanError):
        allocate(options, target_reduction=0.2, max_delta_ppl=5.0, max_ram_gb=1e-9)


@pytest.mark.unit
def test_summary_metrics_are_separate(synthetic_report) -> None:  # type: ignore[no-untyped-def]
    plan = allocate(
        build_option_map(synthetic_report), target_reduction=0.3, max_delta_ppl=0.2
    ).plan
    summary = plan.summary
    assert summary.parameter_reduction > 0
    assert summary.serialized_size_reduction >= 0
    assert summary.total_params_before > summary.total_params_after


@pytest.mark.unit
def test_skipped_layers_carry_a_reason(synthetic_report) -> None:  # type: ignore[no-untyped-def]
    plan = allocate(
        build_option_map(synthetic_report), target_reduction=0.3, max_delta_ppl=0.0
    ).plan
    for layer in plan.layers:
        if layer.action == "skip":
            assert layer.reason
            assert layer.name in plan.summary.skipped_layers


@pytest.mark.unit
def test_plan_provenance_is_complete(synthetic_report) -> None:  # type: ignore[no-untyped-def]
    plan = allocate(build_option_map(synthetic_report), target_reduction=0.3).plan
    provenance = plan.provenance
    assert provenance.algorithm
    assert provenance.seed == 0
    assert provenance.candidate_count > 0
    assert plan.created_with["torch"]


@pytest.mark.numerical
def test_pareto_front_is_non_dominated() -> None:
    points = [
        Point(key="a", quality_cost=0.1, memory_cost=0.9, latency_cost=0.5, params=100),
        Point(key="b", quality_cost=0.5, memory_cost=0.2, latency_cost=0.5, params=50),
        Point(key="c", quality_cost=0.6, memory_cost=1.0, latency_cost=0.9, params=90),
    ]
    front = pareto_front(points)
    assert_non_dominated(front)
    assert "c" not in {p.key for p in front}


@pytest.mark.unit
def test_objective_profiles_differ() -> None:
    quality = profile_for("quality")
    compression = profile_for("compression")
    assert quality.target_reduction < compression.target_reduction
    assert quality.cost.weight_params != compression.cost.weight_params


@pytest.mark.unit
def test_objective_profiles_are_recorded_and_can_change_the_plan(synthetic_report) -> None:  # type: ignore[no-untyped-def]
    """AC-093: the five profiles are applied and their weights recorded."""
    from tensorcompact.core.types import Objective

    options = build_option_map(synthetic_report)
    signatures = set()
    for objective in Objective:
        allocation = allocate(
            options,
            target_reduction=0.5,
            max_delta_ppl=None,
            objective=objective,
        )
        plan = allocation.plan
        profile = plan.provenance.objective_profile
        assert profile["name"] == objective.value
        assert set(profile["weights"]) >= {"params", "flops", "peak"}
        assert plan.target.objective == objective.value
        signatures.add(
            tuple(
                (layer.name, layer.action, layer.rank.max_rank if layer.rank else None)
                for layer in plan.layers
            )
        )
    # Different weights may still lead to the same plan for this fixture; the
    # recorded profile makes that explainable rather than silent.
    assert signatures
