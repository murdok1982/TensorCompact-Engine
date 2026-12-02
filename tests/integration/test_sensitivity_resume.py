"""Sensitivity sweep resume reuses completed probes and guards the signature (AC-087)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tensorcompact.core.config import ProfileConfig
from tensorcompact.core.errors import IncompatibleResumeError
from tensorcompact.profiler import sensitivity


@pytest.mark.integration
def test_resume_reuses_completed_pairs_and_guards_signature(tmp_path: Path, tiny_model) -> None:  # type: ignore[no-untyped-def]
    checkpoint = tmp_path / "sweep.json"
    batches = [{"input_ids": torch.randint(0, 64, (1, 8))} for _ in range(2)]
    layers = {"lm_head": tiny_model.lm_head}
    config = ProfileConfig(ranks=(2,), seq_len=8, max_samples=2)

    sensitivity.profile_sensitivity(
        tiny_model, batches, layers, config=config, seed=0, checkpoint_path=checkpoint
    )

    calls = {"count": 0}
    original = sensitivity._decompose_layer

    def spy(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls["count"] += 1
        return original(*args, **kwargs)

    import types

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(sensitivity, "_decompose_layer", spy)
        report = sensitivity.profile_sensitivity(
            tiny_model, batches, layers, config=config, seed=0, checkpoint_path=checkpoint
        )
        assert calls["count"] == 0
        assert isinstance(report, types.SimpleNamespace) or report.curves
        with pytest.raises(IncompatibleResumeError):
            sensitivity.profile_sensitivity(
                tiny_model, batches, layers, config=config, seed=1, checkpoint_path=checkpoint
            )
    finally:
        monkeypatch.undo()
