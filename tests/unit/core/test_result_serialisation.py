"""Every SDK result serialises to finite, tensor-free JSON (AC-004)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import jsonschema
import pytest
import torch

from tensorcompact.core.types import DecompositionResult, RankPolicy
from tensorcompact.math.svd_decomposer import RankSpec, tt_svd
from tensorcompact.math.tensorize import from_factors

SCHEMA = json.loads(
    (Path(__file__).resolve().parents[3] / "schemas" / "result.schema.json").read_text()
)


def _walk(value, path="/"):  # type: ignore[no-untyped-def]
    if isinstance(value, dict):
        for key, item in value.items():
            _walk(item, f"{path}{key}/")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _walk(item, f"{path}{index}/")
    elif isinstance(value, float):
        assert math.isfinite(value), f"non-finite value at {path}: {value}"
    else:
        assert not isinstance(value, torch.Tensor), f"tensor at {path}"


@pytest.mark.unit
def test_decomposition_result_is_finite_and_schema_valid() -> None:
    shape = from_factors((4, 4), (4, 4), 16, 16)
    result = tt_svd(torch.randn(16, 16), shape, RankSpec(policy=RankPolicy.FIXED, max_rank=2))
    payload = result.to_json()
    _walk(payload)
    jsonschema.validate(payload, SCHEMA)
    assert "cores" not in payload


@pytest.mark.unit
def test_result_json_is_strictly_serialisable() -> None:
    result = DecompositionResult(
        method="fixture",
        logical_shape=(2, 2),
        representation="dense",
        ranks=(1, 1),
        relative_error=0.0,
        weighted_relative_error=None,
        weighted_error_regret=None,
        params=4,
        elapsed_s=0.0,
        peak_bytes=16,
        precision="float32",
    )
    payload = result.to_json()
    json.dumps(payload, allow_nan=False)
    _walk(payload)
    jsonschema.validate(payload, SCHEMA)
