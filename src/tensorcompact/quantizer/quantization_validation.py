"""Quantization error measurement in weight *and* activation space (AC-135)."""

from __future__ import annotations

from typing import Any

import torch

from tensorcompact.quantizer.group_quantization import quantization_error


def weight_space(original: torch.Tensor, restored: torch.Tensor) -> dict[str, float]:
    return quantization_error(original, restored)


@torch.no_grad()
def activation_space(
    original: torch.nn.Module,
    quantized: torch.nn.Module,
    sample: torch.Tensor,
) -> dict[str, float]:
    """Output-space MSE / relative error for the same input."""
    reference = original(sample).float()
    candidate = quantized(sample).float()
    diff = reference - candidate
    mse = float(diff.pow(2).mean())
    denom = float(reference.pow(2).mean())
    return {
        "output_mse": mse,
        "output_relative_mse": mse / denom if denom else 0.0,
        "max_abs": float(diff.abs().max()) if diff.numel() else 0.0,
    }


def summarise(errors: dict[str, dict[str, float]]) -> dict[str, Any]:
    if not errors:
        return {"layers": 0}
    max_rel = max((e.get("relative_frobenius", 0.0) for e in errors.values()), default=0.0)
    mean_rel = sum(e.get("relative_frobenius", 0.0) for e in errors.values()) / len(errors)
    return {
        "layers": len(errors),
        "max_relative_frobenius": max_rel,
        "mean_relative_frobenius": mean_rel,
    }


def assert_bitwidth_monotonic(errors_8bit: dict[str, float], errors_4bit: dict[str, float]) -> bool:
    """int8 error must not exceed int4 error on the same tensor (AC-131)."""
    return errors_8bit["relative_frobenius"] <= errors_4bit["relative_frobenius"] + 1e-9
