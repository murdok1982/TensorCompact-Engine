"""Sequential TT-SVD / MPO decomposition (SPEC §6.4).

Two sweeps are implemented:

* **left** (default) — cores are left-orthonormal, the singular values are
  absorbed into the residual. This is the construction that makes the error
  identity ``||W - W_hat||^2 = sum_k eps_k^2`` hold exactly.
* **right** — mirrors the sweep, producing right-orthonormal cores.

A ``balanced`` variant splits ``sqrt(S)`` between neighbours. It is *not* a
universal requirement: all three reconstruct the same tensor, they differ only
in where the spectrum lives (``AC-036``).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch

from tensorcompact.core.errors import InvalidMPOShapeError, NumericalError
from tensorcompact.core.types import Canonical, DecompositionResult, RankPolicy
from tensorcompact.math.numerics import (
    ensure_finite,
    frobenius_norm,
    relative_frobenius_error,
    svd,
    working_dtype,
)
from tensorcompact.math.tensorize import TensorShape, crop, tensorize, untensorize


@dataclass(frozen=True)
class RankSpec:
    """Exactly one of the four policies is active."""

    policy: RankPolicy | str = RankPolicy.ENERGY
    max_rank: int = 64
    energy: float = 0.99
    tolerance: float = 1e-3
    budget_params: int | None = None

    def __post_init__(self) -> None:
        # Coerce str -> RankPolicy so `is` comparisons are identity-safe.
        if not isinstance(self.policy, RankPolicy):
            object.__setattr__(self, "policy", RankPolicy(self.policy))
        if self.max_rank < 1:
            raise NumericalError("max_rank must be >= 1")


def _bond_rank(
    singular_values: torch.Tensor,
    spec: RankSpec,
    *,
    max_possible: int,
    step_tolerance: float,
) -> tuple[int, float, float]:
    """Choose a rank; return ``(rank, discarded_mass, retained_energy)``."""
    s = singular_values.to(torch.float64)
    total = float((s**2).sum())
    if total <= 0.0:
        return 1, 0.0, 1.0
    cap = min(spec.max_rank, max_possible, int(s.numel()))

    if spec.policy is RankPolicy.FIXED:
        rank = cap
    elif spec.policy is RankPolicy.ENERGY:
        cum = torch.cumsum(s**2, dim=0) / total
        idx = int(torch.searchsorted(cum, torch.tensor(spec.energy, dtype=cum.dtype)))
        rank = int(min(idx + 1, cap))
    elif spec.policy is RankPolicy.TOLERANCE:
        tail = total - torch.cumsum(s**2, dim=0)
        # Smallest r whose discarded mass is within the per-step tolerance.
        ok = torch.nonzero(tail <= step_tolerance**2, as_tuple=False)
        rank = int(ok[0].item()) + 1 if ok.numel() else cap
        rank = min(rank, cap)
    elif spec.policy is RankPolicy.BUDGET:
        rank = cap
    else:  # pragma: no cover - enum is exhaustive
        raise NumericalError(f"unknown rank policy {spec.policy}")

    rank = max(1, rank)
    kept = float((s[:rank] ** 2).sum())
    # `per_step_error` stores eps_k (a norm), not eps_k^2: the identity asserted
    # in AC-032 is ||W - W_hat||^2 = sum_k eps_k^2 = sum_k discarded_mass_k.
    return rank, math.sqrt(max(total - kept, 0.0)), kept / total


def _budget_rank(shape: TensorShape, budget: int, max_rank: int) -> int:
    """Largest uniform rank whose parameter count fits ``budget``."""
    sites = shape.site_dims
    middle = sum(sites[1:-1]) if len(sites) > 2 else 0
    ends = sites[0] + sites[-1]

    def params(r: int) -> int:
        return int(r * ends + r * r * middle)

    if params(1) > budget:
        return 1
    lo, hi = 1, max_rank
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if params(mid) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def tt_svd(
    weight: torch.Tensor,
    shape: TensorShape,
    spec: RankSpec | None = None,
    *,
    canonical: Canonical = Canonical.LEFT,
    dtype: torch.dtype | None = None,
) -> DecompositionResult:
    """Decompose ``weight`` into MPO cores with the requested rank policy."""
    spec = spec or RankSpec()
    if weight.dim() != 2 or tuple(weight.shape) != (shape.logical_out, shape.logical_in):
        raise InvalidMPOShapeError(
            f"weight shape {tuple(weight.shape)} does not match logical "
            f"{(shape.logical_out, shape.logical_in)}"
        )
    ensure_finite(weight, name="weight")
    work = weight if dtype is None else weight.to(dtype)
    start = time.perf_counter()

    sites = shape.site_dims
    cores: list[torch.Tensor] = []
    per_step_error: list[float] = []
    per_step_energy: list[float] = []

    # The interleaved tensor is passed anonymously so the sweeps can drop it
    # after the first bond: keeping it alive until reconstruction doubles the
    # resident footprint (AC-038).
    if canonical is Canonical.RIGHT:
        cores, per_step_error, per_step_energy = _sweep_right(
            tensorize(work, shape), shape, spec, sites
        )
    else:
        cores, per_step_error, per_step_energy = _sweep_left(
            tensorize(work, shape), shape, spec, sites, balanced=canonical is Canonical.BALANCED
        )

    elapsed = time.perf_counter() - start
    recon = reconstruct_from_cores(cores, shape)
    rel = relative_frobenius_error(crop(work, shape), crop(recon, shape))
    ranks = (*(int(c.shape[0]) for c in cores), 1)
    params = sum(int(c.numel()) for c in cores)
    peak = _estimate_peak(shape, ranks, work.element_size())

    return DecompositionResult(
        method="tt_svd",
        logical_shape=(shape.logical_out, shape.logical_in),
        representation="mpo",
        ranks=ranks,
        relative_error=rel,
        weighted_relative_error=None,
        weighted_error_regret=None,
        params=params,
        elapsed_s=elapsed,
        peak_bytes=peak,
        precision=str(work.dtype).replace("torch.", ""),
        cores=cores,
        per_step_error=per_step_error,
        per_step_energy=per_step_energy,
        details={
            "canonical": str(canonical),
            "policy": str(spec.policy),
            "padded_out": shape.padded_out,
            "padded_in": shape.padded_in,
            "padding_overhead": shape.padding_overhead,
            "discarded_mass": math.sqrt(sum(e * e for e in per_step_error)),
        },
    )


def _sweep_left(
    interleaved: torch.Tensor,
    shape: TensorShape,
    spec: RankSpec,
    sites: tuple[int, ...],
    *,
    balanced: bool,
) -> tuple[list[torch.Tensor], list[float], list[float]]:
    d = shape.order
    cores: list[torch.Tensor] = []
    errors: list[float] = []
    energies: list[float] = []

    budget_rank = (
        _budget_rank(shape, spec.budget_params, spec.max_rank)
        if spec.policy is RankPolicy.BUDGET and spec.budget_params
        else None
    )

    flat = interleaved.reshape(*sites)
    norm = frobenius_norm(flat)
    step_tol = spec.tolerance * norm / math.sqrt(max(d - 1, 1)) if norm > 0 else spec.tolerance

    residual = flat.unsqueeze(0)  # leading rank r_0 = 1
    # ``residual`` keeps the storage alive through the first bond only; after
    # the first sweep step the interleaved buffer can be reclaimed.
    del flat, interleaved
    for k in range(d - 1):
        r_prev = residual.shape[0]
        mat = residual.reshape(r_prev * sites[k], -1)
        u, s, vh = svd(mat)
        rank_spec = spec
        if budget_rank is not None:
            rank_spec = RankSpec(policy=RankPolicy.FIXED, max_rank=budget_rank)
        r, err, energy = _bond_rank(
            s,
            rank_spec,
            max_possible=min(mat.shape),
            step_tolerance=step_tol,
        )
        core = u[:, :r].reshape(r_prev, shape.out_factors[k], shape.in_factors[k], r)
        if balanced:
            root = s[:r].sqrt()
            core = core * root.view(1, 1, 1, -1)
            residual = (root.view(-1, 1) * vh[:r]).reshape(r, *sites[k + 1 :])
        else:
            residual = (s[:r].view(-1, 1) * vh[:r]).reshape(r, *sites[k + 1 :])
        cores.append(core.contiguous())
        errors.append(err)
        energies.append(energy)

    final = residual.reshape(residual.shape[0], shape.out_factors[-1], shape.in_factors[-1], 1)
    cores.append(final.contiguous())
    return cores, errors, energies


def _sweep_right(
    interleaved: torch.Tensor,
    shape: TensorShape,
    spec: RankSpec,
    sites: tuple[int, ...],
) -> tuple[list[torch.Tensor], list[float], list[float]]:
    d = shape.order
    cores_rev: list[torch.Tensor] = []
    errors_rev: list[float] = []
    energies_rev: list[float] = []

    flat = interleaved.reshape(*sites)
    norm = frobenius_norm(flat)
    step_tol = spec.tolerance * norm / math.sqrt(max(d - 1, 1)) if norm > 0 else spec.tolerance

    residual = flat.unsqueeze(-1)  # trailing rank r_d = 1
    del flat, interleaved
    for k in range(d - 1, 0, -1):
        r_next = residual.shape[-1]
        mat = residual.reshape(-1, sites[k] * r_next)
        u, s, vh = svd(mat)
        r, err, energy = _bond_rank(
            s,
            spec,
            max_possible=min(mat.shape),
            step_tolerance=step_tol,
        )
        core = vh[:r].reshape(r, shape.out_factors[k], shape.in_factors[k], r_next)
        residual = (u[:, :r] * s[:r]).reshape(*sites[:k], r)
        cores_rev.append(core.contiguous())
        errors_rev.append(err)
        energies_rev.append(energy)

    first = residual.reshape(1, shape.out_factors[0], shape.in_factors[0], residual.shape[-1])
    cores = [first.contiguous(), *list(reversed(cores_rev))]
    errors = list(reversed(errors_rev))
    energies = list(reversed(energies_rev))
    return cores, errors, energies


def reconstruct_from_cores(cores: list[torch.Tensor], shape: TensorShape) -> torch.Tensor:
    """Contract cores into the padded dense matrix (testing/export only)."""
    if len(cores) != shape.order:
        raise InvalidMPOShapeError(f"expected {shape.order} cores, got {len(cores)}")
    acc = cores[0]
    if acc.shape[0] != 1:
        raise InvalidMPOShapeError("first core must have leading rank 1")
    for core in cores[1:]:
        acc = torch.tensordot(acc, core, dims=([-1], [0]))
    if acc.shape[-1] != 1:
        raise InvalidMPOShapeError("last core must have trailing rank 1")
    squashed = acc.squeeze(-1).squeeze(0)
    return untensorize(squashed, shape)


def _estimate_peak(shape: TensorShape, ranks: tuple[int, ...], element_size: int) -> int:
    peak = 0
    prefix = 1
    for k in range(shape.order):
        prefix *= shape.site_dims[k]
        peak = max(peak, prefix * ranks[k + 1] * element_size)
    return int(peak)


__all__ = [
    "RankSpec",
    "reconstruct_from_cores",
    "tt_svd",
    "working_dtype",
]
