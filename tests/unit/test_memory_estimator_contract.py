"""Memory-estimator contracts: core byte accounting and formula/confidence (AC-015/016)."""

from __future__ import annotations

import pytest
import torch

from tensorcompact.hardware.memory_estimator import estimate_core_bytes, estimate_resources


@pytest.mark.unit
def test_core_storage_estimate_within_one_percent() -> None:
    """AC-015: the estimate matches sum(numel * element_size) within 1%."""
    cores = [
        torch.zeros(3, 4, dtype=torch.float32),
        torch.zeros(2, 5, dtype=torch.float32),
        torch.zeros(1, 7, dtype=torch.float32),
    ]
    measured = sum(int(core.numel() * core.element_size()) for core in cores)
    estimate = estimate_core_bytes(cores)
    assert abs(estimate - measured) / measured <= 0.01


@pytest.mark.unit
def test_temp_workspace_formula_and_confidence_are_reported() -> None:
    """AC-016: formulas and confidence are explicit and the peak is never zero."""
    estimate = estimate_resources(
        total_params=10_000_000,
        eligible_params=6_000_000,
        largest_layer_params=1_000_000,
        dtype="float32",
        trainable=True,
    )
    assert estimate.confidence
    assert estimate.peak_bytes > 0
    for key in ("source_weights", "padded_copy", "svd_workspace", "cores", "peak"):
        assert key in estimate.formulas
        assert estimate.formulas[key]
    assert "dtype_bytes" in estimate.formulas["source_weights"]
