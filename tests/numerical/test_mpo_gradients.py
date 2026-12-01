"""Gradient correctness for MPOLinear (AC-062)."""

from __future__ import annotations

import pytest
import torch

from tensorcompact.core.types import RankPolicy
from tensorcompact.math.mpo_linear import MPOLinear
from tensorcompact.math.tensorize import from_factors


def _double_layer(seed: int, max_rank: int = 3) -> MPOLinear:
    torch.manual_seed(seed)
    shape = from_factors((4, 4), (4, 4), 16, 16)
    weight = torch.randn(16, 16, dtype=torch.float64)
    layer, _ = MPOLinear.from_weight(weight, shape, policy=RankPolicy.FIXED, max_rank=max_rank)
    return layer.double()


@pytest.mark.numerical
def test_input_gradient_matches_finite_difference() -> None:
    layer = _double_layer(2)
    x = torch.randn(3, 16, dtype=torch.float64, requires_grad=True)
    (layer(x) ** 2).sum().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    eps = 1e-6
    probe = torch.zeros_like(x)
    probe[0, 3] = eps
    with torch.no_grad():
        loss_plus = float((layer(x + probe) ** 2).sum())
        loss_minus = float((layer(x - probe) ** 2).sum())
    numeric = (loss_plus - loss_minus) / (2 * eps)
    analytic = float(x.grad[0, 3])
    assert abs(numeric - analytic) <= 1e-4 * max(abs(numeric), 1.0)


@pytest.mark.numerical
def test_core_gradients_are_nonzero() -> None:
    torch.manual_seed(3)
    shape = from_form = from_factors((4, 4), (4, 4), 16, 16)
    layer, _ = MPOLinear.from_weight(
        torch.randn(16, 16), shape, policy=RankPolicy.FIXED, max_rank=3
    )
    out = layer(torch.randn(2, 16))
    out.pow(2).sum().backward()
    grads = [core.grad for core in layer.cores]
    assert all(g is not None for g in grads)
    assert any(float(g.abs().sum()) > 0 for g in grads if g is not None)
    assert from_form is shape


@pytest.mark.unit
def test_backward_from_arbitrary_leading_dims() -> None:
    layer = _double_layer(5)
    x = torch.randn(2, 3, 16, dtype=torch.float64)
    layer(x).sum().backward()
    assert all(core.grad is not None for core in layer.cores)
