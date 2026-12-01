"""Shared pytest fixtures.

Conventions every test module follows:

* Hardware-dependent tests use ``@pytest.mark.gpu``; a CPU-only host must skip
  them with a reason, never fail.
* Fixtures take an explicit seed; no test relies on another test's RNG state.
* Numerical tolerances come from ``SPEC.md §6.13`` and are quoted in failures.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="session")
def seed() -> int:
    return 0


@pytest.fixture(scope="session")
def tiny_config():  # type: ignore[no-untyped-def]
    transformers = pytest.importorskip("transformers", reason="transformers extra not installed")
    return transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
    )


@pytest.fixture
def tiny_model(tiny_config, seed: int):  # type: ignore[no-untyped-def]
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(seed)
    model = transformers.Qwen2ForCausalLM(tiny_config)
    model.eval()
    return model


@pytest.fixture
def tiny_saved_model(tmp_path: Path, tiny_model):  # type: ignore[no-untyped-def]
    """A local, offline model directory in safetensors format."""
    path = tmp_path / "source"
    tiny_model.save_pretrained(str(path), safe_serialization=True)
    return path


@pytest.fixture
def synthetic_report(tiny_model):  # type: ignore[no-untyped-def]
    from tensorcompact.optimizer.policy_engine import profile_for  # noqa: F401
    from tensorcompact.profiler.sensitivity_report import Curve, Probe, make_report
    from tensorcompact.surgeon.layer_adapters import discover_projections

    _adapter, refs = discover_projections(tiny_model, tiny_model.config)
    curves = [
        Curve(
            layer=ref.layer_name,
            projection=ref.projection,
            source_shape=ref.shape,
            probes=[
                Probe(rank=k, relative_error=0.05 * k, delta_ppl=0.02 * k, kl=0.001 * k)
                for k in (2, 4, 8)
            ],
        )
        for ref in refs
    ]
    return make_report(
        model={"id": "tiny", "revision": None, "hash": "deadbeef"},
        dataset={"path": "synthetic", "sha256": "cafe", "samples": 4},
        seed=0,
        baseline={"perplexity": 20.0, "tokens": 128},
        curves=curves,
        config={},
    )


@pytest.fixture
def compressed_artifact(tmp_path: Path, tiny_model, synthetic_report):  # type: ignore[no-untyped-def]
    from tensorcompact.optimizer.budget_allocator import allocate
    from tensorcompact.optimizer.compression_search import build_option_map
    from tensorcompact.surgeon.model_surgeon import compress_model

    options = build_option_map(synthetic_report)
    allocation = allocate(options, target_reduction=0.4, max_delta_ppl=0.2, seed=0)
    out = tmp_path / "artifact"
    result = compress_model(
        tiny_model,
        allocation.plan,
        out,
        config=tiny_model.config.to_dict(),
        model_architecture="qwen2",
    )
    return out, result
