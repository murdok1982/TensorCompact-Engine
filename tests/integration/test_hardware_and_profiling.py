"""Hardware discovery, estimation and profiling behaviour (AC-010..AC-016, AC-080..AC-087)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tensorcompact.core.errors import InsufficientResourcesError
from tensorcompact.hardware.hardware_detector import detect_hardware
from tensorcompact.hardware.hardware_profile import HardwareProfile
from tensorcompact.hardware.memory_estimator import (
    assert_resources_available,
    estimate_resources,
    kv_cache_bytes,
)
from tensorcompact.profiler.activation_collector import collect_activations
from tensorcompact.profiler.layer_hooks import weight_fingerprint


@pytest.mark.unit
def test_cpu_only_host_reports_reason() -> None:
    profile = detect_hardware()
    assert profile.cpu.logical_cores >= 1
    assert profile.memory.total_bytes > 0
    if not torch.cuda.is_available():
        assert profile.gpu.devices == []
        assert profile.gpu.reason == "cuda_unavailable"


@pytest.mark.unit
def test_profile_is_stable_and_schema_valid() -> None:
    import json
    from pathlib import Path

    import jsonschema

    first = detect_hardware().to_json()
    second = detect_hardware().to_json()
    first.pop("generated_at")
    second.pop("generated_at")
    assert first == second
    HardwareProfile.model_validate(first)
    schema = json.loads(
        (
            Path(__file__).resolve().parents[2] / "schemas" / "hardware_profile.schema.json"
        ).read_text()
    )
    jsonschema.validate(first, schema)


@pytest.mark.unit
def test_triton_import_failure_reports_exception_class(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """AC-012: a captured import error class name must be reported, not raised."""
    import builtins
    import importlib.util

    import torch

    from tensorcompact.hardware.backend_capabilities import probe_triton

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):  # type: ignore[no-untyped-def]
        if name == "triton":
            raise ImportError("simulated triton failure")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(builtins, "__import__", fake_import)

    capability = probe_triton()
    assert capability.available is False
    assert "ImportError" in (capability.reason or "")


@pytest.mark.unit
def test_failed_capability_import_is_reported_not_raised() -> None:
    profile = detect_hardware()
    for name, cap in profile.capabilities.items():
        if not cap.available:
            assert cap.reason, f"{name} must carry a reason"


@pytest.mark.unit
def test_estimator_line_items_and_formulas() -> None:
    estimate = estimate_resources(
        total_params=1_000_000,
        eligible_params=600_000,
        largest_layer_params=100_000,
        dtype="float32",
        max_rank=16,
    )
    assert estimate.peak_bytes > 0
    assert estimate.svd_workspace_bytes > 0
    assert estimate.formulas
    assert estimate.to_json()["peak_bytes"] == estimate.peak_bytes


@pytest.mark.unit
def test_preflight_refuses_insufficient_memory() -> None:
    profile = detect_hardware()
    huge = estimate_resources(
        total_params=10**12, eligible_params=10**12, largest_layer_params=10**10
    )
    with pytest.raises(InsufficientResourcesError) as excinfo:
        assert_resources_available(huge, profile)
    assert excinfo.value.context["binding_resource"] in {"ram", "disk"}
    assert excinfo.value.context["deficit_bytes"] > 0


@pytest.mark.unit
def test_kv_cache_formula() -> None:
    assert kv_cache_bytes(
        layers=2, kv_heads=1, head_dim=8, seq_len=16, batch=1, element_bytes=2
    ) == (2 * 2 * 1 * 8 * 16 * 1 * 2)


@pytest.mark.integration
def test_activation_collector_restores_model(tiny_model) -> None:  # type: ignore[no-untyped-def]
    from tensorcompact.surgeon.layer_adapters import discover_projections

    _adapter, refs = discover_projections(tiny_model, tiny_model.config)
    layers = {ref.layer_name: ref.module for ref in refs[:4]}
    before = weight_fingerprint(tiny_model)
    hooks_before = sum(len(m._forward_hooks) for m in tiny_model.modules())

    batches = [{"input_ids": torch.randint(0, 64, (1, 8))} for _ in range(2)]
    stats = collect_activations(tiny_model, batches, layers)

    after = weight_fingerprint(tiny_model)
    hooks_after = sum(len(m._forward_hooks) for m in tiny_model.modules())
    assert before == after, "profiling must not mutate weights"
    assert hooks_before == hooks_after, "hooks must be removed"
    assert stats
    assert all(s.count > 0 for s in stats.values())
    covariance = next(s.covariance for s in stats.values() if s.covariance is not None)
    assert torch.isfinite(covariance).all()


@pytest.mark.integration
def test_sensitivity_report_schema_and_resume(tmp_path: Path, tiny_model) -> None:  # type: ignore[no-untyped-def]
    from tensorcompact.core.config import ProfileConfig
    from tensorcompact.profiler.sensitivity import profile_sensitivity
    from tensorcompact.profiler.sensitivity_report import load_report, make_report, save_report
    from tensorcompact.surgeon.layer_adapters import discover_projections

    _adapter, refs = discover_projections(tiny_model, tiny_model.config)
    layers = {ref.layer_name: ref.module for ref in refs[:2]}
    batches = [{"input_ids": torch.randint(0, 64, (1, 8))} for _ in range(2)]
    config = ProfileConfig(ranks=(2, 4), seq_len=8, max_samples=2)
    checkpoint = tmp_path / "ckpt.json"

    report = profile_sensitivity(
        tiny_model,
        batches,
        layers,
        config=config,
        checkpoint_path=checkpoint,
        dataset_info={"path": "synthetic", "sha256": "abc", "samples": 2},
    )
    assert report.baseline["perplexity"] > 0
    assert len(report.curves) == len(layers)
    for curve in report.curves:
        assert len(curve.probes) == 2
        for probe in curve.probes:
            assert probe.delta_ppl is not None
            assert probe.kl is not None
    assert checkpoint.is_file()

    path = tmp_path / "report.json"
    save_report(report, path)
    again = load_report(path)
    assert len(again.curves) == len(report.curves)

    empty = make_report(
        model={"id": "x"},
        dataset={"path": "x", "sha256": "x", "samples": 0},
        seed=0,
        baseline={"perplexity": 1.0},
        curves=[],
        config={},
    )
    assert empty.curves == []


@pytest.mark.unit
def test_no_fabricated_sensitivity_for_unprobed_ranks() -> None:
    from tensorcompact.profiler.sensitivity_report import Curve, Probe, make_report

    report = make_report(
        model={"id": "x"},
        dataset={"path": "x", "sha256": "x", "samples": 1},
        seed=0,
        baseline={"perplexity": 1.0},
        curves=[
            Curve(
                layer="l",
                projection="q_proj",
                source_shape=(8, 8),
                probes=[
                    Probe(rank=4, relative_error=0.1, delta_ppl=None, kl=None, reason="not_probed")
                ],
            )
        ],
        config={},
    )
    probe = report.curves[0].probes[0]
    assert probe.delta_ppl is None and probe.reason == "not_probed"
    assert report.best_rank("l", max_delta_ppl=1.0) is None


@pytest.mark.unit
def test_corrupted_checkpoint_is_not_reused(tmp_path: Path) -> None:
    from tensorcompact.profiler.sensitivity_report import read_checkpoint

    path = tmp_path / "broken.json"
    path.write_text("{not json")
    assert read_checkpoint(path) == {}


@pytest.mark.unit
def test_calibration_loader_is_deterministic(tmp_path: Path) -> None:
    from tensorcompact.integrations.datasets import load_dataset

    path = tmp_path / "calib.jsonl"
    path.write_text(
        "\n".join(json.dumps({"text": f"sample {i}"}) for i in range(20)), encoding="utf-8"
    )
    a = load_dataset(path, seed=7, max_samples=5)
    b = load_dataset(path, seed=7, max_samples=5)
    assert [s.text for s in a] == [s.text for s in b]
    assert a.sha256 == b.sha256


@pytest.mark.unit
def test_empty_dataset_raises(tmp_path: Path) -> None:
    from tensorcompact.core.errors import EmptyDatasetError
    from tensorcompact.integrations.datasets import load_dataset

    path = tmp_path / "empty.txt"
    path.write_text("   \n\n  \n")
    with pytest.raises(EmptyDatasetError):
        load_dataset(path)
