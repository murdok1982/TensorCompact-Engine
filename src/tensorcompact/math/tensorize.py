"""Tensorisation: 2-D padding, reshape (view), interleave (copy), crop.

The index convention is normative (``SPEC §6.1``, ``docs/mathematical-foundations/
tensor-conventions.md``): this module is the only place allowed to reshape or
permute a weight matrix into a tensor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from tensorcompact.core.errors import InvalidMPOShapeError
from tensorcompact.core.types import PaddingRecord


@dataclass(frozen=True)
class TensorShape:
    """A validated tensorisation of ``(out_features, in_features)``."""

    order: int
    out_factors: tuple[int, ...]
    in_factors: tuple[int, ...]
    logical_out: int
    logical_in: int

    def __post_init__(self) -> None:
        if self.order != len(self.out_factors) or self.order != len(self.in_factors):
            raise InvalidMPOShapeError(
                f"order {self.order} does not match factor lengths "
                f"({len(self.out_factors)}, {len(self.in_factors)})"
            )
        if any(f < 1 for f in self.out_factors + self.in_factors):
            raise InvalidMPOShapeError("every factor must be >= 1")

    @property
    def padded_out(self) -> int:
        return math.prod(self.out_factors)

    @property
    def padded_in(self) -> int:
        return math.prod(self.in_factors)

    @property
    def site_dims(self) -> tuple[int, ...]:
        return tuple(m * n for m, n in zip(self.out_factors, self.in_factors, strict=True))

    @property
    def exact(self) -> bool:
        return self.padded_out == self.logical_out and self.padded_in == self.logical_in

    @property
    def padding_overhead(self) -> float:
        base = self.logical_in * self.logical_out
        if base == 0:
            return 0.0
        return (self.padded_in * self.padded_out) / base - 1.0

    def padding_record(self) -> PaddingRecord:
        return PaddingRecord(
            logical_in=self.logical_in,
            logical_out=self.logical_out,
            padded_in=self.padded_in,
            padded_out=self.padded_out,
            in_factors=self.in_factors,
            out_factors=self.out_factors,
        )

    def core_shapes(self, ranks: tuple[int, ...]) -> list[tuple[int, int, int, int]]:
        if len(ranks) != self.order + 1:
            raise InvalidMPOShapeError(
                f"expected {self.order + 1} ranks (r_0..r_d), got {len(ranks)}"
            )
        if ranks[0] != 1 or ranks[-1] != 1:
            raise InvalidMPOShapeError("boundary ranks r_0 and r_d must both be 1")
        return [
            (ranks[k], self.out_factors[k], self.in_factors[k], ranks[k + 1])
            for k in range(self.order)
        ]

    def full_ranks(self) -> tuple[int, ...]:
        """Bond ranks of an exact (untruncated) decomposition."""
        sites = self.site_dims
        total = math.prod(sites)
        ranks = [1]
        cum = 1
        for k in range(self.order - 1):
            cum *= sites[k]
            ranks.append(min(cum, total // cum))
        ranks.append(1)
        return tuple(ranks)

    def params_for(self, ranks: tuple[int, ...]) -> int:
        return sum(r0 * m * n * r1 for r0, m, n, r1 in self.core_shapes(ranks))


def pad_matrix(weight: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
    """Zero-pad ``weight`` to ``(out_features, in_features)`` with trailing zeros."""
    m, n = weight.shape
    if m == out_features and n == in_features:
        return weight
    if m > out_features or n > in_features:
        raise InvalidMPOShapeError(
            f"cannot pad {tuple(weight.shape)} down to {(out_features, in_features)}"
        )
    # F.pad order is reversed: (last_dim_left, last_dim_right, first_left, first_right)
    return torch.nn.functional.pad(weight, (0, in_features - n, 0, out_features - m))


def tensorize(weight: torch.Tensor, shape: TensorShape) -> torch.Tensor:
    """``(M, N) -> (m_1, n_1, ..., m_d, n_d)``.

    ``reshape`` is a view; the interleaving ``permute`` is a copy of the whole
    tensor (``ADR-002``) and that cost is part of the memory budget.
    """
    m, n = weight.shape
    if (m, n) != (shape.logical_out, shape.logical_in):
        raise InvalidMPOShapeError(
            f"weight is {(m, n)} but the shape was built for "
            f"{(shape.logical_out, shape.logical_in)}"
        )
    padded = pad_matrix(weight, shape.padded_out, shape.padded_in)
    d = shape.order
    split = padded.reshape(*shape.out_factors, *shape.in_factors)
    perm: list[int] = []
    for k in range(d):
        perm.extend([k, d + k])
    return split.permute(perm).contiguous()


def untensorize(tensor: torch.Tensor, shape: TensorShape) -> torch.Tensor:
    """Inverse of :func:`tensorize`, returning the padded ``(M', N')`` matrix."""
    d = shape.order
    perm: list[int] = []
    for k in range(d):
        perm.extend([k, d + k])
    inverse = [perm.index(i) for i in range(2 * d)]
    split = tensor.permute(inverse)
    return split.reshape(shape.padded_out, shape.padded_in)


def crop(weight: torch.Tensor, shape: TensorShape) -> torch.Tensor:
    """Crop a padded matrix back to its logical shape.

    When the tensor is already exactly the logical shape this is a no-op view:
    copying a 4096² fp32 matrix twice per decomposition is pure waste and
    inflated the measured peak allocation (``AC-038``).
    """
    if weight.shape[0] == shape.logical_out and weight.shape[1] == shape.logical_in:
        return weight
    return weight[: shape.logical_out, : shape.logical_in].contiguous()


def pad_input(x: torch.Tensor, shape: TensorShape) -> torch.Tensor:
    """Zero-pad the last dimension of ``x`` from ``N`` to ``N'``."""
    n = x.shape[-1]
    if n == shape.padded_in:
        return x
    if n != shape.logical_in:
        raise InvalidMPOShapeError(
            f"input has {n} features, expected {shape.logical_in} (logical) "
            f"or {shape.padded_in} (padded)"
        )
    pad = shape.padded_in - n
    return torch.cat([x, x.new_zeros(*x.shape[:-1], pad)], dim=-1)


def from_factors(
    out_factors: tuple[int, ...],
    in_factors: tuple[int, ...],
    logical_out: int,
    logical_in: int,
) -> TensorShape:
    """Build a validated shape, checking that padded dims cover the logical ones."""
    shape = TensorShape(
        order=len(out_factors),
        out_factors=tuple(out_factors),
        in_factors=tuple(in_factors),
        logical_out=logical_out,
        logical_in=logical_in,
    )
    if shape.padded_out < logical_out or shape.padded_in < logical_in:
        raise InvalidMPOShapeError(
            f"padded dims {(shape.padded_out, shape.padded_in)} are smaller than "
            f"logical {(logical_out, logical_in)}"
        )
    return shape
