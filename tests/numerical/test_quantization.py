"""Quantization: bounds, bit-width monotonicity, policy enforcement (AC-130..AC-135)."""

from __future__ import annotations

import pytest
import torch

from tensorcompact.core.config import QuantPolicy
from tensorcompact.core.errors import ConfigValidationError
from tensorcompact.core.types import RankPolicy
from tensorcompact.math.mpo_linear import MPOLinear
from tensorcompact.math.tensorize import from_factors
from tensorcompact.quantizer.group_quantization import (
    bound_holds,
    dequantize,
    quantization_error,
    quantize_affine,
)
from tensorcompact.quantizer.hybrid_quant import QuantizedLinear, apply_policy
from tensorcompact.quantizer.nf4 import dequantize_nf4, quantize_nf4


@pytest.mark.numerical
def test_affine_error_within_group_bound() -> None:
    torch.manual_seed(0)
    weight = torch.randn(32, 64)
    qt = quantize_affine(weight, bits=8, group_size=32)
    assert bound_holds(qt, weight)


@pytest.mark.numerical
def test_int8_beats_int4() -> None:
    torch.manual_seed(1)
    weight = torch.randn(16, 128)
    err8 = quantization_error(weight, dequantize(quantize_affine(weight, bits=8, group_size=32)))
    err4 = quantization_error(weight, dequantize(quantize_affine(weight, bits=4, group_size=32)))
    assert err8["relative_frobenius"] <= err4["relative_frobenius"]
    assert err4["relative_frobenius"] < 1.0


@pytest.mark.numerical
def test_nf4_roundtrip_is_close() -> None:
    torch.manual_seed(2)
    weight = torch.randn(8, 64)
    qt = quantize_nf4(weight)
    restored = dequantize_nf4(qt)
    assert restored.shape == weight.shape
    assert quantization_error(weight, restored)["relative_frobenius"] < 0.6


@pytest.mark.unit
def test_mpo_cores_are_never_quantized_by_default(tiny_model) -> None:  # type: ignore[no-untyped-def]
    shape = from_factors((4, 4), (4, 4), 16, 16)
    layer, _ = MPOLinear.from_weight(
        torch.randn(16, 16), shape, policy=RankPolicy.FIXED, max_rank=2
    )
    model = torch.nn.Sequential(layer, torch.nn.Linear(16, 16))
    before = layer.cores[0].dtype

    result = apply_policy(model, QuantPolicy(dense_default="int8"))
    assert layer.cores[0].dtype == before
    assert any("core" not in name for name in result.skipped)
    assert result.converted == ["1:int8"]


@pytest.mark.unit
def test_enabling_core_quantization_is_refused(tiny_model) -> None:  # type: ignore[no-untyped-def]
    model = torch.nn.Sequential(torch.nn.Linear(16, 16))
    with pytest.raises(ConfigValidationError):
        apply_policy(model, QuantPolicy(quantize_mpo_cores=True))


@pytest.mark.unit
def test_quantized_linear_runs_and_reports_reference() -> None:
    weight = torch.randn(8, 16)
    bias = torch.randn(8)
    qt = quantize_affine(weight, bits=8, group_size=16)
    layer = QuantizedLinear(qt, in_features=16, out_features=8, bias=bias)
    x = torch.randn(3, 16)
    out = layer(x)
    assert out.shape == (3, 8)
    assert layer.reference_fallback is True
    assert "reference" in repr(layer)


@pytest.mark.unit
def test_unsupported_bit_width_rejected() -> None:
    from tensorcompact.core.errors import NumericalError

    with pytest.raises(NumericalError):
        quantize_affine(torch.randn(4, 32), bits=6)


@pytest.mark.numerical
def test_activation_space_reports_output_mse() -> None:
    """AC-135: activation-space error is reported next to weight-space error."""
    from tensorcompact.quantizer.quantization_validation import activation_space, summarise

    torch.manual_seed(4)
    linear = torch.nn.Linear(16, 8)
    qt = quantize_affine(linear.weight.detach(), bits=8, group_size=8)
    quantized = QuantizedLinear(qt, in_features=16, out_features=8, bias=linear.bias)
    metrics = activation_space(linear, quantized, torch.randn(5, 16))
    assert metrics["output_mse"] >= 0.0
    assert metrics["output_relative_mse"] >= 0.0
    assert metrics["max_abs"] >= 0.0
    summary = summarise({"0": {"relative_frobenius": 0.01}})
    assert summary["layers"] == 1
