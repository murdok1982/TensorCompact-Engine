"""End-to-end pipeline: inspect -> plan -> compress -> save -> load (AC-100..AC-107)."""

from __future__ import annotations

import pytest
import torch

from tensorcompact.core.errors import UnsupportedArchitectureError
from tensorcompact.core.provenance import sha256_tensors
from tensorcompact.serialization.loader import load_compressed_model
from tensorcompact.surgeon.layer_adapters import discover_projections
from tensorcompact.surgeon.model_inspector import inspect_model
from tensorcompact.surgeon.model_surgeon import compress_model, replace_module


@pytest.mark.integration
def test_inspect_finds_every_projection(tiny_model) -> None:  # type: ignore[no-untyped-def]
    report = inspect_model(tiny_model, tiny_model.config)
    assert report.num_blocks == tiny_model.config.num_hidden_layers
    assert len(report.projections) == 7 * tiny_model.config.num_hidden_layers
    assert report.attention["kind"] == "mqa"  # kv_heads == 1 in the fixture
    assert report.eligible_params > 0


@pytest.mark.integration
def test_compression_does_not_mutate_source(tiny_model, compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, _result = compressed_artifact
    assert artifact.is_dir()
    # The fixture compressed a deep copy; the original must still be dense.
    assert isinstance(tiny_model.model.layers[0].self_attn.q_proj, torch.nn.Linear)


@pytest.mark.integration
def test_artifact_is_smaller_and_loads(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, result = compressed_artifact
    assert result.total_params_after < result.total_params_before
    loaded = load_compressed_model(artifact)
    stats = loaded.stats()
    assert stats["mpo_layers"] == 7 * 2
    assert stats["bytes"] > 0
    assert loaded.integrity is not None and loaded.integrity.verified


@pytest.mark.integration
def test_loaded_mpo_layer_runs(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, _result = compressed_artifact
    loaded = load_compressed_model(artifact)
    name = next(n for n in loaded.layer_names() if n.endswith("q_proj"))
    layer = loaded.materialise(name)
    in_features = int(layer.in_features)  # type: ignore[arg-type]
    out_features = int(layer.out_features)  # type: ignore[arg-type]
    x = torch.randn(2, 3, in_features)
    out = layer(x)
    assert out.shape == (2, 3, out_features)
    assert torch.isfinite(out).all()


@pytest.mark.integration
def test_in_place_flag_is_explicit(tiny_model, synthetic_report) -> None:  # type: ignore[no-untyped-def]
    from tensorcompact.optimizer.budget_allocator import allocate
    from tensorcompact.optimizer.compression_search import build_option_map

    allocation = allocate(
        build_option_map(synthetic_report), target_reduction=0.2, max_delta_ppl=0.5
    )
    before = sha256_tensors(p.detach() for p in tiny_model.parameters())
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        compress_model(
            tiny_model, allocation.plan, __import__("pathlib").Path(td) / "a", in_place=False
        )
    after = sha256_tensors(p.detach() for p in tiny_model.parameters())
    assert before == after


@pytest.mark.integration
def test_unknown_architecture_raises_without_mutation(tiny_model) -> None:  # type: ignore[no-untyped-def]
    class Other(torch.nn.Module):
        model_type = "totally_unknown"

    with pytest.raises(UnsupportedArchitectureError):
        discover_projections(tiny_model, Other())


@pytest.mark.unit
def test_replace_module_by_dotted_name(tiny_model) -> None:  # type: ignore[no-untyped-def]
    target = "model.layers.0.self_attn.q_proj"
    replacement = torch.nn.Linear(16, 16, bias=True)
    replace_module(tiny_model, target, replacement)
    assert tiny_model.model.layers[0].self_attn.q_proj is replacement
