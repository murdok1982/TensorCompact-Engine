"""TT/MPO adapters exposing the tensor methods through the decomposer protocol."""

from __future__ import annotations

from typing import Any

import torch

from tensorcompact.core.types import DecompositionResult, RankPolicy
from tensorcompact.math.activation_aware import activation_aware_mpo
from tensorcompact.math.shape_optimizer import search
from tensorcompact.math.svd_decomposer import RankSpec, tt_svd
from tensorcompact.math.tensorize import TensorShape, from_factors


def resolve_shape(
    weight: torch.Tensor,
    shape: TensorShape | None,
    *,
    order: int | None,
    max_rank: int,
) -> TensorShape:
    if shape is not None:
        return shape
    orders = (order,) if order else (2, 3, 4)
    result = search(
        int(weight.shape[0]),
        int(weight.shape[1]),
        orders=orders,
        max_rank=max_rank,
    )
    return result.selected.shape


class TTSVDDecomposer:
    """MPO decomposition via sequential TT-SVD."""

    name = "tt_svd"

    def fit(
        self,
        weight: torch.Tensor,
        *,
        shape: TensorShape | None = None,
        order: int | None = None,
        policy: str = "energy",
        max_rank: int = 64,
        energy: float = 0.99,
        tolerance: float = 1e-3,
        **_: Any,
    ) -> DecompositionResult:
        resolved = resolve_shape(weight, shape, order=order, max_rank=max_rank)
        spec = RankSpec(
            policy=RankPolicy(policy),
            max_rank=max_rank,
            energy=energy,
            tolerance=tolerance,
        )
        return tt_svd(weight, resolved, spec)


class ActivationAwareMPO:
    """Activation-weighted MPO decomposition (requires a covariance)."""

    name = "activation_aware_mpo"

    def fit(
        self,
        weight: torch.Tensor,
        *,
        covariance: torch.Tensor,
        shape: TensorShape | None = None,
        order: int | None = None,
        policy: str = "energy",
        max_rank: int = 64,
        regularization: float = 1e-5,
        variant: str = "retensorize",
        **_: Any,
    ) -> DecompositionResult:
        resolved = resolve_shape(weight, shape, order=order, max_rank=max_rank)
        spec = RankSpec(policy=RankPolicy(policy), max_rank=max_rank)
        return activation_aware_mpo(
            weight,
            covariance,
            resolved,
            spec,
            regularization=regularization,
            variant=variant,
        )


tt_svd_decomposer = TTSVDDecomposer()
activation_mpo_decomposer = ActivationAwareMPO()


def factors_for(weight: torch.Tensor, order: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Convenience: exact factors for a small synthetic weight."""
    result = search(int(weight.shape[0]), int(weight.shape[1]), orders=(order,))
    cand = result.selected
    return cand.shape.out_factors, cand.shape.in_factors


__all__ = [
    "ActivationAwareMPO",
    "TTSVDDecomposer",
    "activation_mpo_decomposer",
    "factors_for",
    "from_factors",
    "resolve_shape",
    "tt_svd_decomposer",
]
