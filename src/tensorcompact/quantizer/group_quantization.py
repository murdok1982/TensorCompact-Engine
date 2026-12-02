"""Group-wise affine / symmetric quantization (reference implementation).

This is a correctness reference, **not** a high-performance INT4 kernel: it
dequantizes before the matmul. ``reference_fallback`` is therefore always true.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from tensorcompact.core.errors import NumericalError

SUPPORTED_BITS = (4, 8)


@dataclass
class QuantizedTensor:
    q: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    bits: int
    group_size: int
    scheme: str
    shape: tuple[int, ...]
    reference_fallback: bool = True

    def to_json(self) -> dict[str, Any]:
        return {
            "bits": self.bits,
            "group_size": self.group_size,
            "scheme": self.scheme,
            "shape": list(self.shape),
            "groups": int(self.scales.numel()),
            "reference_fallback": self.reference_fallback,
        }


def _groups(x: torch.Tensor, group_size: int) -> tuple[torch.Tensor, tuple[int, ...]]:
    flat = x.reshape(-1, x.shape[-1])
    pad = (-flat.shape[-1]) % group_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    return flat.reshape(-1, flat.shape[-1] // group_size, group_size), x.shape


def quantize_affine(
    weight: torch.Tensor, *, bits: int = 8, group_size: int = 128
) -> QuantizedTensor:
    """Asymmetric group quantization with ``|w - w_hat| <= scale / 2``."""
    if bits not in SUPPORTED_BITS:
        raise NumericalError(f"unsupported bit width {bits}; supported: {SUPPORTED_BITS}")
    if not torch.isfinite(weight).all():
        raise NumericalError("cannot quantize a tensor containing NaN/Inf")
    g, shape = _groups(weight.float(), group_size)
    w_min = g.min(dim=-1, keepdim=True).values
    w_max = g.max(dim=-1, keepdim=True).values
    levels = float(2**bits - 1)
    scale = (w_max - w_min) / levels
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    zero = torch.round(-w_min / scale).clamp(0, levels)
    q = torch.clamp(torch.round(g / scale) + zero, 0, levels)
    return QuantizedTensor(
        q=q.reshape(-1, group_size).to(torch.uint8),
        scales=scale.squeeze(-1).reshape(-1).clone(),
        zeros=zero.squeeze(-1).clone(),
        bits=bits,
        group_size=group_size,
        scheme="affine",
        shape=shape,
    )


def quantize_symmetric(
    weight: torch.Tensor, *, bits: int = 8, group_size: int = 128
) -> QuantizedTensor:
    """Symmetric integer quantization (zero-point fixed at 0)."""
    if bits not in SUPPORTED_BITS:
        raise NumericalError(f"unsupported bit width {bits}")
    if not torch.isfinite(weight).all():
        raise NumericalError("cannot quantize a tensor containing NaN/Inf")
    g, shape = _groups(weight.float(), group_size)
    qmax = float(2 ** (bits - 1) - 1)
    absmax = g.abs().max(dim=-1, keepdim=True).values
    scale = torch.where(absmax > 0, absmax / qmax, torch.ones_like(absmax))
    q = torch.clamp(torch.round(g / scale), -qmax, qmax)
    return QuantizedTensor(
        q=q.reshape(-1, group_size).to(torch.int8),
        scales=scale.squeeze(-1).reshape(-1).clone(),
        zeros=torch.zeros(scale.numel(), dtype=torch.float32),
        bits=bits,
        group_size=group_size,
        scheme="symmetric",
        shape=shape,
    )


def dequantize(qt: QuantizedTensor) -> torch.Tensor:
    """Reconstruct the float tensor, accumulating in fp32."""
    q = qt.q.to(torch.float32).reshape(qt.scales.numel(), qt.group_size)
    if qt.scheme == "affine":
        w = (q - qt.zeros.reshape(-1, 1)) * qt.scales.reshape(-1, 1)
    else:
        w = q * qt.scales.reshape(-1, 1)
    total = 1
    for dim in qt.shape:
        total *= int(dim)
    return w.reshape(-1)[:total].reshape(qt.shape).to(torch.float32)


def quantization_error(weight: torch.Tensor, restored: torch.Tensor) -> dict[str, float]:
    diff = (weight.float() - restored.float()).abs()
    denom = weight.float().norm().item()
    return {
        "max_abs": float(diff.max()) if diff.numel() else 0.0,
        "mean_abs": float(diff.mean()) if diff.numel() else 0.0,
        "relative_frobenius": float(diff.norm() / denom) if denom else 0.0,
    }


def bound_holds(qt: QuantizedTensor, weight: torch.Tensor) -> bool:
    restored = dequantize(qt)
    per_group_scale = qt.scales.repeat_interleave(qt.group_size).view(-1)[: weight.numel()]
    diff = (weight.reshape(-1).float() - restored.reshape(-1).float()).abs()
    return bool((diff <= per_group_scale / 2 + 1e-6).all())
