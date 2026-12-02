"""AC-061: MPO forward never materialises the dense weight and stays in a small budget."""

from __future__ import annotations

import pytest
import torch

from tensorcompact.core.types import RankPolicy
from tensorcompact.hardware.memory_measurement import measure_tensor_peak
from tensorcompact.math.mpo_linear import MPOLinear
from tensorcompact.math.shape_optimizer import optimize_tensorization

SIZE = 4096
MAX_RANK = 8
BUDGET_FRACTION = 0.25


@pytest.mark.performance
def test_forward_peak_allocation_is_a_fraction_of_dense(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    candidate = optimize_tensorization(SIZE, SIZE, orders=(2,), max_rank=MAX_RANK)
    torch.manual_seed(0)
    weight = torch.randn(SIZE, SIZE)
    layer, _ = MPOLinear.from_weight(
        weight, candidate.shape, policy=RankPolicy.FIXED, max_rank=MAX_RANK
    )
    probe = torch.randn(1, SIZE)

    calls = {"count": 0}
    original = MPOLinear.reconstruct_weight

    def spy(self):  # type: ignore[no-untyped-def]
        calls["count"] += 1
        return original(self)

    monkeypatch.setattr(MPOLinear, "reconstruct_weight", spy)
    output, sample = measure_tensor_peak(lambda: layer(probe))

    dense_bytes = SIZE * SIZE * weight.element_size()
    assert output.shape == (1, SIZE)
    assert calls["count"] == 0
    assert sample.available, sample.reason
    assert sample.peak_bytes <= BUDGET_FRACTION * dense_bytes, (
        f"forward peak={sample.peak_bytes} B exceeds {BUDGET_FRACTION:.0%} of dense={dense_bytes} B"
    )
