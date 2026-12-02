"""MPO contract gaps: ALS refinement, state_dict and artifact round-trips (AC-043/063/065)."""

from __future__ import annotations

import copy
from itertools import pairwise
from pathlib import Path

import pytest
import torch

from tensorcompact.core.types import RankPolicy
from tensorcompact.math.decomposers.iterative import low_rank
from tensorcompact.math.mpo_linear import MPOLinear
from tensorcompact.math.tensorize import from_factors
from tensorcompact.serialization.loader import load_compressed_model
from tensorcompact.serialization.serializer import save_compressed_model


def _layer() -> MPOLinear:
    torch.manual_seed(0)
    shape = from_factors((8, 8), (8, 8), 64, 64)
    layer, _ = MPOLinear.from_weight(
        torch.randn(64, 64), shape, policy=RankPolicy.FIXED, max_rank=4
    )
    return layer


@pytest.mark.numerical
def test_als_refinement_is_monotone_and_reports_rejection(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """AC-043: objective is non-increasing; a worse sweep is flagged, not kept."""
    torch.manual_seed(3)
    weight = torch.randn(24, 20)
    result = low_rank.fit(weight, rank=4, sweeps=3)
    history = result.details["objective_history"]
    assert len(history) >= 2
    for previous, current in pairwise(history):
        assert current <= previous + 1e-6
    assert result.details["refinement_rejected"] is False

    class _Solution:
        def __init__(self, solution: torch.Tensor) -> None:
            self.solution = solution

    solutions = iter([torch.zeros(4, 24), torch.zeros(4, 20)])
    monkeypatch.setattr(torch.linalg, "lstsq", lambda *_args, **_kwargs: _Solution(next(solutions)))
    rejected = low_rank.fit(weight, rank=4, sweeps=1)
    assert rejected.details["refinement_rejected"] is True
    assert rejected.details["objective_history"][-1] > rejected.details["objective_history"][0]


@pytest.mark.unit
def test_state_dict_roundtrip_preserves_forward_and_metadata() -> None:
    """AC-063: state_dict round-trip preserves tensorisation and outputs."""
    layer = _layer()
    clone = MPOLinear(
        [torch.zeros_like(core) for core in layer.cores],
        layer.shape,
        bias=None,
        method=layer.method,
    )
    clone.load_state_dict(layer.state_dict())
    assert clone.shape == layer.shape
    assert clone.padded_in == layer.padded_in
    assert clone.padded_out == layer.padded_out
    probe = torch.randn(3, 64)
    assert torch.equal(clone(probe), layer(probe))


@pytest.mark.integration
def test_artifact_roundtrip_preserves_mpo_forward(tmp_path: Path) -> None:
    """AC-065: save to safetensors, reload and compare forward outputs."""
    layer = _layer()
    probe = torch.randn(2, 64)
    expected = layer(probe)
    model = torch.nn.Sequential(layer)
    save_compressed_model(model, tmp_path, model_architecture="synthetic")
    loaded = load_compressed_model(tmp_path)
    restored = loaded.materialise("0")
    assert isinstance(restored, MPOLinear)
    assert hasattr(restored, "padded_in")
    assert restored(probe).allclose(expected, atol=1e-6)
    assert loaded.manifest.padding_metadata["0"].padded_in == layer.padded_in
    # The loaded module is independent of the original object.
    assert not torch.equal(restored.cores[0], torch.zeros_like(restored.cores[0]))
    copy.deepcopy(restored)
