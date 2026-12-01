"""Decomposer registry contract (AC-040, AC-041, AC-042)."""

from __future__ import annotations

import pytest
import torch

from tensorcompact.core.errors import UnknownDecompositionError
from tensorcompact.math.decomposers import decompose, decomposers, list_methods


@pytest.mark.unit
def test_all_methods_exist() -> None:
    names = list_methods()
    for required in (
        "exact_svd",
        "truncated_svd",
        "randomized_svd",
        "low_rank",
        "iterative_svd",
        "tt_svd",
    ):
        assert required in names


@pytest.mark.unit
def test_every_method_populates_required_fields() -> None:
    torch.manual_seed(0)
    weight = torch.randn(32, 24)
    for name in list_methods():
        kwargs: dict[str, object] = {}
        if name == "activation_aware_mpo":
            kwargs["covariance"] = torch.eye(24)
        if name in ("truncated_svd", "randomized_svd", "low_rank", "iterative_svd"):
            kwargs["rank"] = 4
        if name in ("tt_svd", "activation_aware_mpo"):
            kwargs["max_rank"] = 4
        result = decompose(name, weight, **kwargs)
        assert result.method
        assert result.logical_shape == (32, 24)
        assert result.ranks
        assert result.params > 0
        assert result.relative_error >= 0.0
        assert result.precision
        assert result.cores


@pytest.mark.unit
def test_unknown_method_lists_alternatives() -> None:
    with pytest.raises(UnknownDecompositionError) as excinfo:
        decompose("magic_svd", torch.randn(8, 8))
    assert "tt_svd" in excinfo.value.hint


@pytest.mark.numerical
def test_randomized_matches_exact_within_tolerance() -> None:
    torch.manual_seed(11)
    torch.manual_seed(3)
    u = torch.randn(48, 8)
    v = torch.randn(8, 40)
    spectrum = torch.logspace(0, -4, 8)
    weight = (u * spectrum) @ v

    exact = decompose("truncated_svd", weight, rank=6)
    approx = decompose("randomized_svd", weight, rank=6, oversample=10, n_iter=2, seed=0)
    assert approx.relative_error <= exact.relative_error * 1.05 + 1e-6


@pytest.mark.unit
def test_registry_lists_names() -> None:
    assert len(decomposers) >= 7
    assert decomposers.names() == sorted(decomposers.names())
