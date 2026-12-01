"""MPOLinear forward semantics, metadata and no-dense-materialisation (AC-060..067)."""

from __future__ import annotations

import pytest
import torch

from tensorcompact.core.errors import DtypeMismatchError, InvalidMPOShapeError
from tensorcompact.core.types import RankPolicy
from tensorcompact.math.mpo_linear import MPOLinear
from tensorcompact.math.tensorize import from_factors


def _layer(m: int, n: int, out_f: tuple[int, ...], in_f: tuple[int, ...], rank: int) -> MPOLinear:
    torch.manual_seed(0)
    shape = from_factors(out_f, in_f, m, n)
    weight = torch.randn(m, n)
    layer, _ = MPOLinear.from_weight(weight, shape, policy=RankPolicy.FIXED, max_rank=rank)
    return layer


@pytest.mark.numerical
@pytest.mark.parametrize(
    ("m", "n", "out_f", "in_f"),
    [
        (32, 32, (4, 8), (8, 4)),
        (64, 32, (8, 8), (4, 8)),
        (64, 64, (4, 4, 4), (4, 4, 4)),
    ],
)
def test_forward_matches_dense_reconstruction(m: int, n: int, out_f, in_f) -> None:  # type: ignore[no-untyped-def]
    layer = _layer(m, n, out_f, in_f, rank=8)
    for lead in [(n,), (5, n), (2, 3, n)]:
        x = torch.randn(*lead)
        got = layer(x)
        expected = x.reshape(-1, n) @ layer.reconstruct_weight().mT
        expected = expected.reshape(*lead[:-1], m)
        assert torch.allclose(got, expected, atol=1e-4)


@pytest.mark.unit
def test_bias_and_metadata_roundtrip() -> None:
    shape = from_factors((8, 8), (8, 8), 64, 64)
    weight = torch.randn(64, 64)
    bias = torch.randn(64)
    layer, _ = MPOLinear.from_weight(weight, shape, policy=RankPolicy.FIXED, max_rank=4, bias=bias)
    stats = layer.compression_stats()
    assert stats["in_features"] == 64
    assert stats["out_features"] == 64
    assert stats["ranks"][0] == 1 and stats["ranks"][-1] == 1
    assert stats["params"] < stats["dense_params"]
    assert layer.bias is not None


@pytest.mark.unit
def test_empty_batch_and_single_vector() -> None:
    layer = _layer(32, 32, (4, 8), (8, 4), rank=4)
    assert layer(torch.randn(0, 32)).shape == (0, 32)
    assert layer(torch.randn(32)).shape == (32,)


@pytest.mark.unit
def test_dtype_mismatch_is_explicit() -> None:
    layer = _layer(32, 32, (4, 8), (8, 4), rank=4)
    with pytest.raises(DtypeMismatchError):
        layer(torch.randn(2, 32, dtype=torch.float64))


@pytest.mark.unit
def test_bad_core_named() -> None:
    shape = from_factors((4, 4), (4, 4), 16, 16)
    cores = [torch.randn(1, 4, 4, 2), torch.randn(2, 4, 5, 1)]
    with pytest.raises(InvalidMPOShapeError) as excinfo:
        MPOLinear(cores, shape)
    assert "core" in str(excinfo.value)


@pytest.mark.unit
def test_forward_never_calls_reconstruct(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    layer = _layer(64, 64, (8, 8), (8, 8), rank=8)

    def boom(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("forward must not reconstruct the dense weight")

    monkeypatch.setattr(layer, "reconstruct_weight", boom)
    out = layer(torch.randn(4, 64))
    assert torch.isfinite(out).all()
