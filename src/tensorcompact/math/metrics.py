"""Canonical metric definitions (SPEC §6.12).

Every number reported by the framework is produced here, so there is exactly one
definition of perplexity, KL, reduction and error to audit.
"""

from __future__ import annotations

import math

import torch

from tensorcompact.math.numerics import relative_frobenius_error


def reconstruction_error(reference: torch.Tensor, approx: torch.Tensor) -> float:
    """Relative Frobenius error (the default reconstruction metric)."""
    return relative_frobenius_error(reference, approx)


def perplexity_from_nll(total_nll: float, n_tokens: int) -> float:
    """Token-weighted perplexity: ``exp(mean NLL)``."""
    if n_tokens <= 0:
        raise ValueError("n_tokens must be positive")
    return math.exp(total_nll / n_tokens)


def kl_divergence(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    temperature: float = 1.0,
    eps: float = 1e-12,
) -> float:
    """Mean KL(teacher || student) in nats over valid positions."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    t = torch.log_softmax(teacher_logits.double() / temperature, dim=-1)
    s = torch.log_softmax(student_logits.double() / temperature, dim=-1)
    kl = (t.exp() * (t - s)).sum(dim=-1)
    if mask is not None:
        valid = mask.reshape(-1).bool()
        kl = kl.reshape(-1)[valid]
    else:
        kl = kl.reshape(-1)
    if kl.numel() == 0:
        return 0.0
    return float(kl.clamp_min(0.0).mean())


def compression_ratio(dense_params: int, compressed_params: int) -> float:
    if compressed_params <= 0:
        raise ValueError("compressed_params must be positive")
    return dense_params / compressed_params


def parameter_reduction(dense_params: int, compressed_params: int) -> float:
    if dense_params <= 0:
        raise ValueError("dense_params must be positive")
    return 1.0 - compressed_params / dense_params


def serialized_reduction(source_bytes: int, compressed_bytes: int) -> float:
    if source_bytes <= 0:
        raise ValueError("source_bytes must be positive")
    return 1.0 - compressed_bytes / source_bytes


def retained_energy(singular_values: torch.Tensor, rank: int) -> float:
    s = singular_values.double()
    total = float((s**2).sum())
    if total == 0.0:
        return 1.0
    return float((s[:rank] ** 2).sum() / total)
