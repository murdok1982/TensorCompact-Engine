"""Tensorisation invariants (SPEC §6.1, §6.2, §6.7; AC-022)."""

from __future__ import annotations

import pytest
import torch

from tensorcompact.core.errors import InvalidMPOShapeError
from tensorcompact.math.tensorize import (
    TensorShape,
    crop,
    from_factors,
    pad_input,
    pad_matrix,
    tensorize,
    untensorize,
)

SHAPES = [
    (64, 64, (8, 8), (8, 8)),
    (4096, 4096, (64, 64), (64, 64)),
    (11008, 4096, (16, 16, 43), (16, 16, 16)),
    (5120, 3072, (8, 16, 40), (4, 8, 96)),
]


@pytest.mark.numerical
@pytest.mark.parametrize(("m", "n", "out_f", "in_f"), SHAPES)
def test_roundtrip_is_exact(m: int, n: int, out_f: tuple[int, ...], in_f: tuple[int, ...]) -> None:
    torch.manual_seed(0)
    w = torch.randn(m, n, dtype=torch.float32)
    shape = from_factors(out_f, in_f, m, n)
    tensor = tensorize(w, shape)
    assert tensor.shape == tuple(_interleave(out_f, in_f))
    restored = crop(untensorize(tensor, shape), shape)
    assert torch.allclose(restored, w, atol=1e-6)
    assert shape.padding_overhead == 0.0


def _interleave(out_f: tuple[int, ...], in_f: tuple[int, ...]) -> list[int]:
    dims: list[int] = []
    for o, i in zip(out_f, in_f, strict=True):
        dims.extend([o, i])
    return dims


@pytest.mark.unit
def test_permute_copies_not_views() -> None:
    """ADR-002: the interleaving is a copy, and its cost must be accounted for."""
    w = torch.randn(64, 64)
    shape = from_factors((8, 8), (8, 8), 64, 64)
    tensor = tensorize(w, shape)
    assert tensor.data_ptr() != w.data_ptr()


@pytest.mark.numerical
def test_padding_is_lossless() -> None:
    torch.manual_seed(1)
    w = torch.randn(100, 30)
    x = torch.randn(30)
    shape = from_factors((8, 16), (4, 8), 100, 30)
    padded = pad_matrix(w, shape.padded_out, shape.padded_in)
    x_pad = pad_input(x, shape)
    out = padded @ x_pad
    assert torch.allclose(out[:100], w @ x, atol=1e-5)
    assert torch.allclose(out[100:], torch.zeros_like(out[100:]))
    assert shape.padding_overhead > 0.0


@pytest.mark.numerical
def test_padding_metadata_is_exact_arithmetic() -> None:
    shape = from_factors((4, 32), (2, 16), 120, 31)
    expected = (shape.padded_out * shape.padded_in) / (120 * 31) - 1.0
    assert shape.padding_overhead == pytest.approx(expected, rel=0, abs=1e-15)


@pytest.mark.unit
def test_bad_factors_rejected() -> None:
    with pytest.raises(InvalidMPOShapeError):
        TensorShape(order=2, out_factors=(2,), in_factors=(2, 2), logical_out=4, logical_in=4)


@pytest.mark.unit
def test_core_shapes_require_boundary_ranks() -> None:
    shape = from_factors((2, 2), (2, 2), 4, 4)
    with pytest.raises(InvalidMPOShapeError):
        shape.core_shapes((2, 2, 1))
    assert shape.core_shapes((1, 2, 1)) == [(1, 2, 2, 2), (2, 2, 2, 1)]
