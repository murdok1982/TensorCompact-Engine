"""Streaming activation covariance estimation (SPEC §6.8)."""

from __future__ import annotations

import torch

from tensorcompact.core.errors import NumericalError
from tensorcompact.math.numerics import ensure_finite


class CovarianceAccumulator:
    """Numerically stable streaming ``E[x x^T]`` (Welford-style, chunked sums)."""

    def __init__(self, dim: int, *, dtype: torch.dtype = torch.float64) -> None:
        self.dim = dim
        self.dtype = dtype
        self._sum = torch.zeros(dim, dim, dtype=dtype)
        self._count = 0
        self._compensation = torch.zeros(dim, dim, dtype=dtype)

    def update(self, activations: torch.Tensor) -> None:
        """Accumulate ``sum_i x_i x_i^T`` for a batch of rows."""
        if activations.shape[-1] != self.dim:
            raise NumericalError(
                f"activation dim {activations.shape[-1]} does not match accumulator {self.dim}"
            )
        flat = activations.reshape(-1, self.dim).to(self.dtype)
        ensure_finite(flat, name="activations")
        if flat.shape[0] == 0:
            return
        block = flat.mT @ flat
        # Kahan compensated summation: long calibration runs accumulate thousands
        # of blocks and plain fp addition would drift measurably.
        y = block - self._compensation
        t = self._sum + y
        self._compensation = (t - self._sum) - y
        self._sum = t
        self._count += int(flat.shape[0])

    @property
    def count(self) -> int:
        return self._count

    def finalize(self, *, add_mean: bool = False) -> torch.Tensor:
        if self._count == 0:
            raise NumericalError("cannot finalise a covariance with zero samples")
        return self._sum / self._count


def covariance_from_samples(samples: torch.Tensor) -> torch.Tensor:
    """Batched reference implementation (used to validate the accumulator)."""
    flat = samples.reshape(-1, samples.shape[-1]).to(torch.float64)
    return (flat.mT @ flat) / flat.shape[0]


def regularize(H: torch.Tensor, relative: float) -> torch.Tensor:
    """Add ``relative * mean(diag) * I`` to a covariance."""
    scale = float(torch.diagonal(H).mean()) if H.numel() else 1.0
    lam = relative * max(scale, 1e-12)
    eye = torch.eye(H.shape[0], dtype=H.dtype, device=H.device)
    return H + lam * eye
