"""Iterative (ALS) and generic low-rank matrix decompositions."""

from __future__ import annotations

import time
from typing import Any

import torch

from tensorcompact.core.types import DecompositionResult
from tensorcompact.math.numerics import ensure_finite, relative_frobenius_error, svd


class LowRankFactorization:
    """``W ~ U V^T`` with ``U`` (M, r) and ``V`` (N, r), followed by LS refinement."""

    name = "low_rank"

    def fit(
        self, weight: torch.Tensor, *, rank: int = 8, sweeps: int = 0, **_: Any
    ) -> DecompositionResult:
        ensure_finite(weight, name="weight")
        start = time.perf_counter()
        m, n = weight.shape
        r = max(1, min(rank, min(m, n)))
        u, s, vh = svd(weight)
        u = u[:, :r] * s[:r].sqrt()
        v = vh[:r].mT * s[:r].sqrt()
        objective = float(torch.linalg.norm(weight - u @ v.mT))
        history = [objective]
        rejected = False
        for _iteration in range(sweeps):
            u = torch.linalg.lstsq(v, weight.mT).solution.mT
            # Keep ``v`` in (n, r) orientation so ``u @ v.mT`` stays (m, n).
            v = torch.linalg.lstsq(u, weight).solution.mT
            new = float(torch.linalg.norm(weight - u @ v.mT))
            history.append(new)
            if new > objective + 1e-6:
                rejected = True  # a non-improving sweep is reported, not silently kept
                break
            objective = new
        approx = u @ v.mT
        elapsed = time.perf_counter() - start
        return DecompositionResult(
            method=self.name,
            logical_shape=(m, n),
            representation="low_rank",
            ranks=(r,),
            relative_error=relative_frobenius_error(weight, approx),
            weighted_relative_error=None,
            weighted_error_regret=None,
            params=int(u.numel() + v.numel()),
            elapsed_s=elapsed,
            peak_bytes=int((m * r + r * n) * weight.element_size()),
            precision=str(weight.dtype).replace("torch.", ""),
            cores=[u, v],
            details={
                "rank": r,
                "sweeps": sweeps,
                "objective_history": history,
                "refinement_rejected": rejected,
            },
        )


class IterativeSVD:
    """Power-iteration refinement of a truncated SVD (monotone objective check)."""

    name = "iterative_svd"

    def fit(
        self,
        weight: torch.Tensor,
        *,
        rank: int = 8,
        sweeps: int = 2,
        **_: Any,
    ) -> DecompositionResult:
        ensure_finite(weight, name="weight")
        start = time.perf_counter()
        m, n = weight.shape
        r = max(1, min(rank, min(m, n)))
        u, s, vh = svd(weight)
        u = u[:, :r].clone()
        v = vh[:r].mT.clone()
        objective = float(torch.linalg.norm(weight - (u * s[:r]) @ vh[:r]))
        history = [objective]
        rejected = False
        for _sweep in range(sweeps):
            v = weight.mT @ u
            v, _rv = torch.linalg.qr(v)
            u = weight @ v
            u, _ru = torch.linalg.qr(u)
            s_new = torch.linalg.svdvals(u.mT @ weight @ v)
            approx = (u * s_new) @ v.mT
            new = float(torch.linalg.norm(weight - approx))
            history.append(new)
            if new > objective + 1e-6:
                rejected = True
                break
            objective = new
        s_final = torch.linalg.svdvals(u.mT @ weight @ v)
        approx = (u * s_final) @ v.mT
        elapsed = time.perf_counter() - start
        return DecompositionResult(
            method=self.name,
            logical_shape=(m, n),
            representation="low_rank",
            ranks=(r,),
            relative_error=relative_frobenius_error(weight, approx),
            weighted_relative_error=None,
            weighted_error_regret=None,
            params=int(u.numel() + v.numel()),
            elapsed_s=elapsed,
            peak_bytes=int((m * r + r * n) * weight.element_size()),
            precision=str(weight.dtype).replace("torch.", ""),
            cores=[u, v],
            details={
                "rank": r,
                "sweeps": sweeps,
                "objective_history": history,
                "refinement_rejected": rejected,
            },
        )


low_rank = LowRankFactorization()
iterative_svd = IterativeSVD()
