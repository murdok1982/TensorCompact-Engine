"""Activation-aware weighted MPO decomposition (SPEC §6.8, ADR-004).

Objective: ``min_W_hat Tr[(W - W_hat) H (W - W_hat)^T]`` with ``H = L L^T``.
The matrix-rank case is solved exactly; the tensor-rank case is a labelled
heuristic whose regret is measured, never assumed away.
"""

from __future__ import annotations

import time

import torch

from tensorcompact.core.errors import InvalidMPOShapeError
from tensorcompact.core.types import DecompositionResult
from tensorcompact.math.numerics import (
    cholesky_or_eigh,
    ensure_finite,
    relative_frobenius_error,
    unwhiten,
    whiten,
)
from tensorcompact.math.svd_decomposer import RankSpec, reconstruct_from_cores, tt_svd
from tensorcompact.math.tensorize import TensorShape, crop


def weighted_error(weight: torch.Tensor, approx: torch.Tensor, chol: torch.Tensor) -> float:
    """Relative weighted error ``||(W - W_hat)L||_F / ||W L||_F``."""
    diff = (weight - approx).to(torch.float64)
    left = weight.to(torch.float64) @ chol.to(torch.float64)
    scaled = diff @ chol.to(torch.float64)
    denom = float(torch.linalg.norm(left))
    if denom == 0.0:
        return float(torch.linalg.norm(scaled))
    return float(torch.linalg.norm(scaled) / denom)


def activation_aware_mpo(
    weight: torch.Tensor,
    covariance: torch.Tensor,
    shape: TensorShape,
    spec: RankSpec | None = None,
    *,
    regularization: float = 1e-5,
    variant: str = "retensorize",
    max_condition: float = 1e8,
    held_out: torch.Tensor | None = None,
) -> DecompositionResult:
    """Decompose ``weight`` in the whitened space of its input activations.

    ``variant='retensorize'`` returns a genuine MPO of the unwhitened optimum.
    ``variant='absorb'`` keeps the whitened cores and records that ``L^{-1}`` must
    be fused into the adjacent layer (exact for the pair, requires graph support).
    """
    spec = spec or RankSpec()
    if weight.dim() != 2 or tuple(weight.shape) != (shape.logical_out, shape.logical_in):
        raise InvalidMPOShapeError(
            f"weight shape {tuple(weight.shape)} does not match logical "
            f"{(shape.logical_out, shape.logical_in)}"
        )
    if covariance.shape != (shape.logical_in, shape.logical_in):
        raise InvalidMPOShapeError(
            f"covariance must be ({shape.logical_in}, {shape.logical_in}), "
            f"got {tuple(covariance.shape)}"
        )
    ensure_finite(weight, name="weight")
    ensure_finite(covariance, name="covariance")
    start = time.perf_counter()

    chol, _reg, method, cond = cholesky_or_eigh(
        covariance.to(torch.float64), regularization=regularization, max_condition=max_condition
    )
    chol = chol.to(weight.dtype)

    whitened = whiten(weight, chol)

    # Reference: plain TT-SVD of W, measured in the weighted metric (AC-054).
    plain = tt_svd(weight, shape, spec)
    plain_matrix = crop(reconstruct_from_cores(plain.cores, shape), shape)
    plain_weighted = weighted_error(weight, plain_matrix, chol)

    # Weighted optimal in the *matrix* rank sense: truncated SVD of the whitened
    # weight, unwhitened exactly (docs/mathematical-foundations/weighted-svd.md §2).
    dec_b = tt_svd(whitened, shape, spec)
    b_hat = crop(reconstruct_from_cores(dec_b.cores, shape), shape)
    w_star = unwhiten(b_hat, chol)

    if variant == "absorb":
        cores = dec_b.cores
        mpo_matrix = crop(reconstruct_from_cores(cores, shape), shape)  # informational only
        note = "L^-1 must be fused into the adjacent layer; cores are in whitened space"
    elif variant == "retensorize":
        dec_w = tt_svd(w_star, shape, spec)
        cores = dec_w.cores
        mpo_matrix = crop(reconstruct_from_cores(cores, shape), shape)
        note = "cores approximate the unwhitened optimum; bandwidth is a heuristic"
    else:  # pragma: no cover - validated by config
        raise ValueError(f"unknown activation-aware variant '{variant}'")

    achieved = weighted_error(weight, mpo_matrix, chol)

    # Matrix-rank reference at the same rank budget, for the regret metric.
    rank_ref = max((r for r in dec_b.ranks[1:-1]), default=1)
    u, s, vh = torch.linalg.svd(whitened.to(torch.float64), full_matrices=False)
    r = min(rank_ref, s.numel())
    best_whitened = (u[:, :r] * s[:r]) @ vh[:r]
    optimum = weighted_error(weight, unwhiten(best_whitened, chol), chol)
    regret = max(0.0, (achieved - optimum) / optimum) if optimum > 0 else 0.0

    elapsed = time.perf_counter() - start
    rel = relative_frobenius_error(weight, mpo_matrix)
    params = sum(int(c.numel()) for c in cores)

    return DecompositionResult(
        method="activation_aware_mpo",
        logical_shape=(shape.logical_out, shape.logical_in),
        representation="mpo",
        ranks=(*(int(c.shape[0]) for c in cores), 1),
        relative_error=rel,
        weighted_relative_error=achieved,
        weighted_error_regret=regret,
        params=params,
        elapsed_s=elapsed,
        peak_bytes=int(shape.padded_out * shape.padded_in * weight.element_size() * 2),
        precision=str(weight.dtype).replace("torch.", ""),
        cores=cores,
        per_step_error=dec_b.per_step_error,
        per_step_energy=dec_b.per_step_energy,
        details={
            "variant": variant,
            "factorisation": method,
            "condition_number": cond,
            "regularization": regularization,
            "plain_weighted_error": plain_weighted,
            "matrix_optimal_weighted_error": optimum,
            "weighted_error_gain_vs_plain": plain_weighted - achieved,
            "rank_reference": rank_ref,
            "note": note,
        },
    )
