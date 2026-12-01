"""Exact, truncated and randomized SVD baselines."""

from __future__ import annotations

import time
from typing import Any

import torch

from tensorcompact.core.types import DecompositionResult
from tensorcompact.math.numerics import ensure_finite, relative_frobenius_error, svd


def _result(
    method: str,
    weight: torch.Tensor,
    approx: torch.Tensor,
    *,
    ranks: tuple[int, ...],
    elapsed: float,
    peak: int,
    details: dict[str, Any] | None = None,
) -> DecompositionResult:
    return DecompositionResult(
        method=method,
        logical_shape=(int(weight.shape[0]), int(weight.shape[1])),
        representation="low_rank",
        ranks=ranks,
        relative_error=relative_frobenius_error(weight, approx),
        weighted_relative_error=None,
        weighted_error_regret=None,
        params=int(approx.shape[0] * approx.shape[1]),
        elapsed_s=elapsed,
        peak_bytes=peak,
        precision=str(weight.dtype).replace("torch.", ""),
        cores=[approx],
        details=details or {},
    )


class ExactSVD:
    """Full SVD reconstruction (rank = min(M, N))."""

    name = "exact_svd"

    def fit(self, weight: torch.Tensor, **_: Any) -> DecompositionResult:
        ensure_finite(weight, name="weight")
        start = time.perf_counter()
        u, s, vh = svd(weight)
        approx = (u * s) @ vh
        elapsed = time.perf_counter() - start
        return _result(
            self.name,
            weight,
            approx,
            ranks=(min(weight.shape),),
            elapsed=elapsed,
            peak=int(weight.numel() * weight.element_size() * 3),
            details={"singular_values_min": float(s.min()), "singular_values_max": float(s.max())},
        )


class TruncatedSVD:
    """Rank-``r`` truncated SVD; optimal for the matrix-rank objective."""

    name = "truncated_svd"

    def fit(self, weight: torch.Tensor, *, rank: int = 8, **_: Any) -> DecompositionResult:
        ensure_finite(weight, name="weight")
        start = time.perf_counter()
        u, s, vh = svd(weight)
        r = max(1, min(rank, int(s.numel())))
        approx = (u[:, :r] * s[:r]) @ vh[:r]
        elapsed = time.perf_counter() - start
        return _result(
            self.name,
            weight,
            approx,
            ranks=(r,),
            elapsed=elapsed,
            peak=int(weight.numel() * weight.element_size() * 3),
            details={"rank": r},
        )


class RandomizedSVD:
    """Halko-Martinsson-Tropp randomized range finder with power iteration."""

    name = "randomized_svd"

    def fit(
        self,
        weight: torch.Tensor,
        *,
        rank: int = 8,
        oversample: int = 10,
        n_iter: int = 2,
        seed: int = 0,
        **_: Any,
    ) -> DecompositionResult:
        ensure_finite(weight, name="weight")
        start = time.perf_counter()
        m, n = weight.shape
        k = max(1, min(rank, min(m, n)))
        width = min(k + oversample, min(m, n))
        gen = torch.Generator(device="cpu").manual_seed(seed)
        omega = torch.randn(n, width, generator=gen, dtype=weight.dtype)
        y = weight @ omega
        for _power in range(n_iter):
            q, _r1 = torch.linalg.qr(y)
            z, _r2 = torch.linalg.qr(weight.mT @ q)
            y = weight @ z
        q, _r = torch.linalg.qr(y)
        b = q.mT @ weight
        ub, s, vh = svd(b)
        u = q @ ub
        approx = (u[:, :k] * s[:k]) @ vh[:k]
        elapsed = time.perf_counter() - start
        return _result(
            self.name,
            weight,
            approx,
            ranks=(k,),
            elapsed=elapsed,
            peak=int(m * width + width * n + m * n) * weight.element_size(),
            details={"rank": k, "oversample": oversample, "power_iterations": n_iter, "seed": seed},
        )


exact_svd = ExactSVD()
truncated_svd = TruncatedSVD()
randomized_svd = RandomizedSVD()
