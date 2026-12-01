"""NF4 (4-bit NormalFloat) reference implementation (QLoRA definition)."""

from __future__ import annotations

import torch

from tensorcompact.quantizer.group_quantization import QuantizedTensor

# 16 quantile midpoints of a standard normal, symmetric (Dettmers et al., 2023).
NF4_LEVELS = torch.tensor(
    [
        -1.0000,
        -0.6962,
        -0.5251,
        -0.3949,
        -0.2844,
        -0.1848,
        -0.0911,
        0.0000,
        0.0796,
        0.1609,
        0.2461,
        0.3379,
        0.4407,
        0.5626,
        0.7230,
        1.0000,
    ],
    dtype=torch.float32,
)
BLOCK_SIZE = 64


def quantize_nf4(weight: torch.Tensor, *, block_size: int = BLOCK_SIZE) -> QuantizedTensor:
    """Block-wise absmax scaling onto the NF4 codebook."""
    flat = weight.reshape(-1, weight.shape[-1]).float()
    pad = (-flat.shape[-1]) % block_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.reshape(-1, flat.shape[-1] // block_size, block_size)
    absmax = blocks.abs().max(dim=-1, keepdim=True).values
    scale = torch.where(absmax > 0, absmax, torch.ones_like(absmax))
    normalized = blocks / scale
    diffs = (normalized.unsqueeze(-1) - NF4_LEVELS.view(1, 1, 1, -1)).abs()
    codes = diffs.argmin(dim=-1).to(torch.uint8)
    return QuantizedTensor(
        q=codes.reshape(-1, flat.shape[-1]),
        scales=scale.squeeze(-1).clone(),
        zeros=torch.zeros(scale.shape[0], dtype=torch.float32),
        bits=4,
        group_size=block_size,
        scheme="nf4",
        shape=tuple(weight.shape),
        reference_fallback=True,
    )


def dequantize_nf4(qt: QuantizedTensor) -> torch.Tensor:
    codes = qt.q.to(torch.long).reshape(-1, qt.group_size)
    values = NF4_LEVELS[codes]
    scaled = values * qt.scales.view(-1, 1)
    flat = scaled.reshape(-1)[: int(torch.tensor(qt.shape).prod())]
    return flat.reshape(qt.shape).float()


def codebook() -> list[float]:
    return [float(v) for v in NF4_LEVELS]
