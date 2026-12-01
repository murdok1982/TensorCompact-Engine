"""``MPOLinear``: a linear layer backed by MPO cores (SPEC §6.9).

The forward pass contracts the cores directly and never materialises the dense
weight (``AC-061``). ``reconstruct_weight`` exists only for tests, export and
debugging.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from tensorcompact.core.errors import DtypeMismatchError, InvalidMPOShapeError
from tensorcompact.core.types import Canonical, RankPolicy
from tensorcompact.math.svd_decomposer import RankSpec, reconstruct_from_cores, tt_svd
from tensorcompact.math.tensorize import (
    TensorShape,
    crop,
    from_factors,
    pad_input,
)


def _validate_cores(cores: list[torch.Tensor], shape: TensorShape) -> None:
    if len(cores) != shape.order:
        raise InvalidMPOShapeError(f"expected {shape.order} cores, got {len(cores)}")
    expected = [(1, shape.out_factors[0], shape.in_factors[0], None)]
    for k, core in enumerate(cores):
        if core.dim() != 4:
            raise InvalidMPOShapeError(f"core {k} must be 4-D, got {core.dim()}-D")
        want_r0 = 1 if k == 0 else cores[k - 1].shape[-1]
        want_m, want_n = shape.out_factors[k], shape.in_factors[k]
        expected.append((want_r0, want_m, want_n, None))
        if tuple(core.shape[:3]) != (want_r0, want_m, want_n):
            raise InvalidMPOShapeError(
                f"core {k} has shape {tuple(core.shape)}, expected "
                f"({want_r0}, {want_m}, {want_n}, r_{k + 1})",
                context={"core_index": k},
            )
    if cores[-1].shape[-1] != 1:
        raise InvalidMPOShapeError(
            f"last core must have trailing rank 1, got {cores[-1].shape[-1]}",
            context={"core_index": len(cores) - 1},
        )


class MPOLinear(nn.Module):
    """Matrix-Product-Operator replacement for ``nn.Linear``."""

    def __init__(
        self,
        cores: list[torch.Tensor],
        shape: TensorShape,
        bias: torch.Tensor | None = None,
        *,
        method: str = "tt_svd",
        chunk_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        _validate_cores(cores, shape)
        self.shape = shape
        self.in_features = shape.logical_in
        self.out_features = shape.logical_out
        self.padded_in = shape.padded_in
        self.padded_out = shape.padded_out
        self.method = method
        self.chunk_tokens = chunk_tokens
        self.extra_metadata = metadata or {}
        self.cores = nn.ParameterList([nn.Parameter(c.detach().clone()) for c in cores])
        if bias is None:
            self.register_parameter("bias", None)
        else:
            if bias.shape != (self.out_features,):
                raise InvalidMPOShapeError(
                    f"bias must have shape ({self.out_features},), got {tuple(bias.shape)}"
                )
            self.bias = nn.Parameter(bias.detach().clone())

    # ------------------------------------------------------------------ build
    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        shape: TensorShape,
        *,
        policy: RankPolicy = RankPolicy.ENERGY,
        max_rank: int = 64,
        bias: torch.Tensor | None = None,
    ) -> tuple[MPOLinear, Any]:
        """Decompose ``weight`` and build a layer; returns ``(layer, result)``."""
        result = tt_svd(
            weight,
            shape,
            RankSpec(policy=policy, max_rank=max_rank),
            canonical=Canonical.LEFT,
        )
        layer = cls(result.cores, shape, bias, method=result.method)
        return layer, result

    @classmethod
    def from_factors(
        cls,
        cores: list[torch.Tensor],
        out_factors: tuple[int, ...],
        in_factors: tuple[int, ...],
        logical_out: int,
        logical_in: int,
        bias: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> MPOLinear:
        shape = from_factors(out_factors, in_factors, logical_out, logical_in)
        return cls(cores, shape, bias, **kwargs)

    # ------------------------------------------------------------------ shape
    @property
    def ranks(self) -> tuple[int, ...]:
        return (*(c.shape[0] for c in self.cores), 1)

    @property
    def weight_numel(self) -> int:
        return sum(int(c.numel()) for c in self.cores)

    def compression_stats(self) -> dict[str, Any]:
        dense = self.in_features * self.out_features
        return {
            "in_features": self.in_features,
            "out_features": self.out_features,
            "padded_in": self.padded_in,
            "padded_out": self.padded_out,
            "order": self.shape.order,
            "out_factors": list(self.shape.out_factors),
            "in_factors": list(self.shape.in_factors),
            "ranks": list(self.ranks),
            "params": self.weight_numel,
            "dense_params": dense,
            "parameter_reduction": 1.0 - self.weight_numel / dense if dense else 0.0,
            "compression_ratio": dense / self.weight_numel if self.weight_numel else 0.0,
            "padding_overhead": self.shape.padding_overhead,
            "method": self.method,
            "dtype": str(self.cores[0].dtype).replace("torch.", ""),
        }

    # ----------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise InvalidMPOShapeError(
                f"input has {x.shape[-1]} features, expected {self.in_features}"
            )
        core_dtype = self.cores[0].dtype
        if x.dtype != core_dtype:
            raise DtypeMismatchError(
                f"input dtype {x.dtype} does not match core dtype {core_dtype}",
                hint="Cast the input explicitly; no silent upcast is performed.",
            )
        lead = x.shape[:-1]
        flat = x.reshape(-1, self.in_features)
        if flat.shape[0] == 0:
            return flat.new_zeros((0, self.out_features)).reshape(*lead, self.out_features)

        chunk = self.chunk_tokens or flat.shape[0]
        if chunk >= flat.shape[0]:
            out = self._contract(flat)
        else:
            out = torch.cat(
                [self._contract(flat[i : i + chunk]) for i in range(0, flat.shape[0], chunk)]
            )
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*lead, self.out_features)

    def _contract(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        padded = pad_input(x, self.shape)
        acc = padded.reshape(batch, 1, self.padded_in, 1)
        for k, core in enumerate(self.cores):
            c = core
            m = self.shape.out_factors[k]
            n = self.shape.in_factors[k]
            m_done, n_rest, r_prev = acc.shape[1], acc.shape[2], acc.shape[3]
            n_next = n_rest // n
            viewed = acc.reshape(batch, m_done, n, n_next, r_prev)
            acc = torch.einsum("boiqp,puia->bouqa", viewed, c)
            acc = acc.reshape(batch, m_done * m, n_next, c.shape[-1])
        if acc.shape[2] != 1 or acc.shape[3] != 1:
            raise InvalidMPOShapeError("contraction did not collapse the bond dimensions")
        return acc.reshape(batch, self.padded_out)[:, : self.out_features]

    # --------------------------------------------------------------- export
    def reconstruct_weight(self) -> torch.Tensor:
        """Materialise the dense weight. Never call this from ``forward``."""
        padded = reconstruct_from_cores([c.detach() for c in self.cores], self.shape)
        return crop(padded, self.shape)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"order={self.shape.order}, ranks={list(self.ranks)}, bias={self.bias is not None}"
        )


def estimate_contraction_flops(
    shape: TensorShape, ranks: tuple[int, ...], batch_tokens: int
) -> int:
    """FLOPs of the left-to-right contraction (SPEC §6.9)."""
    total = 0
    prefix = 1
    for k in range(shape.order):
        prefix *= shape.out_factors[k]
        total += 2 * batch_tokens * prefix * shape.in_factors[k] * ranks[k] * ranks[k + 1]
    return total


def estimate_peak_tokens(shape: TensorShape, ranks: tuple[int, ...]) -> int:
    """Peak temporary elements per token."""
    peak = 0
    prefix = 1
    for k in range(shape.order):
        prefix *= shape.out_factors[k]
        peak = max(peak, prefix * ranks[k + 1])
    return peak


__all__ = ["MPOLinear", "estimate_contraction_flops", "estimate_peak_tokens", "math"]
