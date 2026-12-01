"""Policy application across a model (AC-132)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from tensorcompact.core.config import QuantPolicy
from tensorcompact.core.errors import ConfigValidationError
from tensorcompact.math.mpo_linear import MPOLinear
from tensorcompact.quantizer.group_quantization import QuantizedTensor, quantization_error
from tensorcompact.quantizer.quantization_registry import resolve


class QuantizedLinear(torch.nn.Module):
    """Reference (dequantize-then-matmul) quantized linear layer.

    This is explicitly a *reference* path: it does not save memory at runtime and
    it is slower than fp32. It exists to validate the numerics and metadata.
    """

    q: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor

    def __init__(
        self,
        qt: QuantizedTensor,
        *,
        in_features: int,
        out_features: int,
        bias: torch.Tensor | None = None,
        backend_name: str = "torch_reference",
    ) -> None:
        super().__init__()
        self.qt = qt
        self.in_features = in_features
        self.out_features = out_features
        self.backend_name = backend_name
        self.reference_fallback = True
        self.register_buffer("q", qt.q)
        self.register_buffer("scales", qt.scales)
        self.register_buffer("zeros", qt.zeros)
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = torch.nn.Parameter(bias.detach().clone())

    def dense_weight(self) -> torch.Tensor:
        from tensorcompact.quantizer.quantization_registry import backends

        backend = backends.get(self.backend_name)
        current = QuantizedTensor(
            q=self.q,
            scales=self.scales,
            zeros=self.zeros,
            bits=self.qt.bits,
            group_size=self.qt.group_size,
            scheme=self.qt.scheme,
            shape=self.qt.shape,
        )
        return torch.as_tensor(backend.dequantize(current))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dense_weight().to(x.dtype)
        bias = self.bias
        bias_tensor: torch.Tensor | None = None
        if bias is not None:
            bias_tensor = bias.to(x.dtype)
        return F.linear(x, w, bias_tensor)

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, bits={self.qt.bits}, "
            f"scheme={self.qt.scheme}, reference_fallback=True"
        )


@dataclass
class QuantizationResult:
    converted: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    errors: dict[str, dict[str, float]] = field(default_factory=dict)
    backend: str = "torch_reference"
    reference_fallback: bool = True
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "converted": self.converted,
            "skipped": self.skipped,
            "errors": self.errors,
            "backend": self.backend,
            "reference_fallback": self.reference_fallback,
            "notes": self.notes,
        }


def _bits_for(dtype: str) -> int:
    return {"int8": 8, "int4": 4, "nf4": 4}.get(dtype, 8)


def apply_policy(
    model: torch.nn.Module,
    policy: QuantPolicy,
    *,
    backend: str = "torch_reference",
) -> QuantizationResult:
    """Quantize dense layers per policy; MPO cores are excluded by default."""
    if policy.quantize_mpo_cores:
        raise ConfigValidationError(
            "quantize_mpo_cores=True is not supported: no contraction kernel accepts "
            "quantized cores, and enabling it would silently break error accounting.",
            hint="Keep quantize_mpo_cores=False; quantize dense layers only.",
        )
    chosen, reference_fallback, reason = resolve(backend, strict=False)
    result = QuantizationResult(backend=chosen.name, reference_fallback=reference_fallback)
    if reason:
        result.notes.append(f"backend '{backend}' unavailable ({reason}); using torch_reference")

    sensitive = set(policy.sensitive_layers)
    for name, module in list(model.named_modules()):
        if isinstance(module, MPOLinear):
            result.skipped.append(name)
            continue
        if not isinstance(module, torch.nn.Linear):
            continue
        precision = policy.sensitive_precision if name in sensitive else policy.dense_default
        if precision in ("fp32", "fp16", "bf16"):
            result.skipped.append(f"{name}:{precision}")
            continue
        bits = _bits_for(precision)
        qt = chosen.quantize(module.weight.detach(), bits=bits, group_size=policy.group_size)
        quantized = QuantizedLinear(
            qt,
            in_features=int(module.in_features),
            out_features=int(module.out_features),
            bias=(module.bias.detach() if getattr(module, "bias", None) is not None else None),
            backend_name=chosen.name,
        )
        restored = chosen.dequantize(qt)
        result.errors[name] = quantization_error(module.weight.detach(), restored)
        parent_name, _, leaf = name.rpartition(".")
        parent = model if not parent_name else dict(model.named_modules())[parent_name]
        setattr(parent, leaf, quantized)
        result.converted.append(f"{name}:{precision}")
    return result


def describe(model: torch.nn.Module) -> dict[str, Any]:
    counts = {"mpo": 0, "quantized": 0, "linear": 0}
    for module in model.modules():
        if isinstance(module, MPOLinear):
            counts["mpo"] += 1
        elif isinstance(module, QuantizedLinear):
            counts["quantized"] += 1
        elif isinstance(module, torch.nn.Linear):
            counts["linear"] += 1
    return counts
