"""Tiny local model: compress -> reload -> generate (AC-103, AC-140).

Everything here runs offline: the model is built from a config and saved with
``save_pretrained``, so no Hugging Face Hub access is involved.
"""

from __future__ import annotations

import copy

import pytest
import torch

from tensorcompact.core.config import GenerationConfig
from tensorcompact.profiler.evaluation import evaluate_perplexity
from tensorcompact.runtime.execution_engine import build_runtime_model
from tensorcompact.runtime.generation_engine import generate
from tensorcompact.serialization.loader import load_compressed_model


@pytest.mark.integration
def test_tiny_hf_end_to_end(compressed_artifact, tiny_model) -> None:  # type: ignore[no-untyped-def]
    artifact, result = compressed_artifact
    base = copy.deepcopy(tiny_model)
    runtime = build_runtime_model(load_compressed_model(artifact), base)

    batches = [{"input_ids": torch.randint(0, 64, (1, 8))} for _ in range(2)]
    before = evaluate_perplexity(tiny_model, batches)
    after = evaluate_perplexity(runtime.model, batches)

    assert result.total_params_after < result.total_params_before
    assert after.perplexity > 0
    # A quality delta must exist and be reported, not assumed away.
    delta = (after.perplexity - before.perplexity) / before.perplexity
    assert delta == delta  # not NaN
    out = generate(runtime.model, [[1, 2, 3]], GenerationConfig(max_new_tokens=2, greedy=True))
    assert len(out.sequences[0]) == 5


@pytest.mark.integration
def test_runtime_matches_transformers_greedy(tiny_model) -> None:  # type: ignore[no-untyped-def]
    prompt = [[1, 2, 3, 4]]
    steps = 4
    input_ids = torch.tensor(prompt)

    reference = tiny_model.generate(
        input_ids,
        max_new_tokens=steps,
        do_sample=False,
        pad_token_id=0,
    )

    ours = generate(
        tiny_model,
        prompt,
        GenerationConfig(max_new_tokens=steps, greedy=True),
    )
    assert ours.sequences[0] == reference[0].tolist(), "greedy generation diverged"


@pytest.mark.integration
def test_runtime_placement_is_reported(tiny_model, compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, _ = compressed_artifact
    runtime = build_runtime_model(
        load_compressed_model(artifact), copy.deepcopy(tiny_model), device="cpu"
    )
    assert all(device == "cpu" for device in runtime.placement.values())
    assert runtime.stats()["placement"]
