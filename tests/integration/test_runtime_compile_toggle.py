"""The runtime compile toggle matches eager or reports why it cannot (AC-147)."""

from __future__ import annotations

import copy

import pytest
import torch

from tensorcompact.runtime.execution_engine import build_runtime_model
from tensorcompact.serialization.loader import load_compressed_model


@pytest.mark.slow
@pytest.mark.integration
def test_compile_toggle_preserves_outputs_or_reports_unavailable(  # type: ignore[no-untyped-def]
    compressed_artifact, tiny_model
) -> None:
    artifact, _result = compressed_artifact
    loaded = load_compressed_model(artifact)
    plain = build_runtime_model(loaded, copy.deepcopy(tiny_model))
    compiled = build_runtime_model(loaded, copy.deepcopy(tiny_model), compile=True)
    input_ids = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        expected = plain.model(input_ids=input_ids).logits
        got = compiled.model(input_ids=input_ids).logits
    if "compile=enabled" in compiled.notes:
        assert torch.allclose(got, expected, atol=1e-5, rtol=1e-5)
    else:
        assert any(note.startswith("compile=") for note in compiled.notes)
