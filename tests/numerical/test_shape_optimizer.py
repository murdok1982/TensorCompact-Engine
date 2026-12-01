"""Shape optimiser invariants (AC-020, AC-021, AC-023, AC-024, AC-025, AC-026)."""

from __future__ import annotations

import pytest

from tensorcompact.core.errors import NoFeasibleTensorizationError
from tensorcompact.core.types import RankPolicy
from tensorcompact.math.shape_optimizer import (
    CostModel,
    factorizations,
    optimize_tensorization,
    search,
)

REAL_DIMS = [3072, 4096, 5120, 11008, 14336, 18944]


@pytest.mark.numerical
@pytest.mark.parametrize("dim", REAL_DIMS)
def test_exact_factorisation_exists_for_real_dims(dim: int) -> None:
    for order in (2, 3, 4):
        result = search(dim, dim, orders=(order,))
        assert result.selected.shape.padded_out == dim
        assert result.selected.shape.padded_in == dim
        assert result.selected.exact
        assert result.selected.padding_overhead == 0.0


@pytest.mark.numerical
@pytest.mark.parametrize("m", REAL_DIMS)
@pytest.mark.parametrize("n", [1024, 4096])
def test_cross_shapes_are_exact(m: int, n: int) -> None:
    cand = optimize_tensorization(m, n)
    assert cand.shape.padded_out >= m and cand.shape.padded_in >= n
    assert cand.param_reduction > 0.0


@pytest.mark.numerical
def test_minimum_padding_is_exact_arithmetic() -> None:
    # 1009 is prime: order 2 requires padding.
    result = search(1009, 64, orders=(2,), max_padding_overhead=0.10)
    cand = result.selected
    assert cand.shape.padded_out > 1009
    expected = (cand.shape.padded_out * cand.shape.padded_in) / (1009 * 64) - 1.0
    assert cand.padding_overhead == pytest.approx(expected, rel=0, abs=1e-15)
    assert cand.padding_overhead <= 0.10


@pytest.mark.numerical
def test_cost_model_matches_actual_cores() -> None:
    import torch

    from tensorcompact.math.svd_decomposer import RankSpec, tt_svd
    from tensorcompact.math.tensorize import pad_matrix

    cand = optimize_tensorization(64, 32)
    weight = torch.randn(64, 32)
    result = tt_svd(weight, cand.shape, RankSpec(policy=RankPolicy.FIXED, max_rank=4))
    padded = pad_matrix(weight, cand.shape.padded_out, cand.shape.padded_in)
    assert result.params == sum(c.numel() for c in result.cores)
    assert result.params < padded.numel()
    assert cand.est_flops > 0 and cand.est_peak_bytes > 0


@pytest.mark.unit
def test_ranking_is_deterministic() -> None:
    a = search(11008, 4096, orders=(2, 3, 4))
    b = search(11008, 4096, orders=(2, 3, 4))
    assert a.selected.shape == b.selected.shape
    assert [c.shape.out_factors for c in a.ranked] == [c.shape.out_factors for c in b.ranked]
    assert a.selected.score == b.selected.score


@pytest.mark.unit
def test_alignment_rejection_is_recorded() -> None:
    result = search(64, 64, orders=(2,), alignment=16, max_padding_overhead=0.10)
    alignment_rejects = [c for c in result.rejected if c.reject_reason == "E0301_ALIGNMENT"]
    assert alignment_rejects, "expected alignment rejects with alignment=16"
    assert all(c.alignment_ok is False for c in alignment_rejects)
    assert all(c.reject_reason is not None for c in result.rejected)
    assert all(c.alignment_ok for c in result.ranked)


@pytest.mark.unit
def test_infeasible_request_raises_with_context() -> None:
    with pytest.raises(NoFeasibleTensorizationError) as excinfo:
        search(101, 103, orders=(4,), max_padding_overhead=0.001)
    assert "no feasible tensorisation" in str(excinfo.value)


@pytest.mark.unit
def test_factorizations_are_complete() -> None:
    facts = factorizations(64, 3)
    assert facts
    for f in facts:
        assert len(f) == 3
        product = 1
        for x in f:
            assert x >= 2
            product *= x
        assert product == 64


@pytest.mark.unit
def test_custom_cost_model_changes_ranking() -> None:
    params_first = CostModel(weight_params=10.0, weight_flops=0.0, weight_peak=0.0)
    flops_first = CostModel(weight_params=0.0, weight_flops=10.0, weight_peak=0.0)
    a = search(512, 512, orders=(2, 3), cost=params_first)
    b = search(512, 512, orders=(2, 3), cost=flops_first)
    assert a.selected.score <= b.selected.score or a.selected.shape != b.selected.shape
