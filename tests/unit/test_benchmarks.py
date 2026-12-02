"""Benchmark harness and report contract (AC-160..AC-165)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tensorcompact.benchmarks.harness import (
    BenchmarkConfig,
    benchmark_pair,
    failed_report,
    render_markdown,
)
from tensorcompact.benchmarks.report import render
from tensorcompact.benchmarks.statistics import measure


@pytest.mark.performance
def test_benchmark_report_contract(tmp_path: Path, tiny_model) -> None:  # type: ignore[no-untyped-def]
    import copy

    compressed = copy.deepcopy(tiny_model)
    report = benchmark_pair(
        tiny_model,
        compressed,
        config=BenchmarkConfig(iterations=2, warmup=1),
        out=tmp_path,
        vocab_size=64,
    )
    markdown = render_markdown(report)
    assert "## Methodology" in markdown
    assert "## Limitations" in markdown
    payload = json.loads((tmp_path / "benchmark_results.json").read_text())
    assert payload["schema_version"] == "1.0"
    assert "raw_samples" in payload
    assert report.quality is not None


@pytest.mark.unit
def test_metrics_are_kept_separate(tmp_path: Path, tiny_model) -> None:  # type: ignore[no-untyped-def]
    import copy

    report = benchmark_pair(tiny_model, copy.deepcopy(tiny_model), out=tmp_path, vocab_size=64)
    payload = report.to_json()
    for key in (
        "parameter_reduction",
        "serialized_size_reduction",
        "memory",
        "latency",
        "quality",
    ):
        assert key in payload
    # There must be no single "compression" figure standing in for all of them.
    assert "compression" not in payload


@pytest.mark.unit
def test_failure_report_fabricates_nothing() -> None:
    report = failed_report("run-x", "model failed to load")
    assert report.status == "failed"
    assert report.original.params == 0
    payload = report.to_json()
    assert payload["status"] == "failed"
    assert payload["limitations"]


@pytest.mark.unit
def test_statistics_include_raw_samples() -> None:
    measurement = measure(lambda: 1 + 1, name="add", warmup=1, iterations=5)
    assert measurement.stats.n == 5
    assert len(measurement.stats.samples) == 5
    assert measurement.stats.median > 0
    assert measurement.metadata["warmup"] == 1


@pytest.mark.unit
def test_json_renderer_is_valid_json(tmp_path: Path) -> None:
    from tensorcompact.benchmarks.metrics import BenchmarkReport, SizeMetrics

    report = BenchmarkReport(
        run_id="x",
        original=SizeMetrics(params=10, bytes_on_disk=40),
        compressed=SizeMetrics(params=5, bytes_on_disk=20),
    )
    payload = json.loads(render(report, "json"))
    assert payload["parameter_reduction"] == 0.5
    assert payload["serialized_size_reduction"] == 0.5


@pytest.mark.unit
def test_mpo_slower_flag_is_honest(tiny_model) -> None:  # type: ignore[no-untyped-def]
    import copy

    report = benchmark_pair(tiny_model, copy.deepcopy(tiny_model), vocab_size=64)
    assert isinstance(report.mpo_slower_than_dense, bool)


@pytest.mark.unit
def test_teacher_cache_invalidation(tmp_path: Path) -> None:
    from tensorcompact.healing.teacher_cache import CacheKey, TeacherCache

    key = CacheKey(teacher_hash="t1", dataset_sha256="d1", temperature=2.0, top_k=None, seq_len=8)
    cache = TeacherCache(tmp_path / "cache", key)
    assert cache.invalidate_reason() == "cache_missing"
    cache.write([{"logits": torch.randn(1, 8, 16)}], {"approximation": "full"})
    assert cache.valid
    assert cache.read() is not None

    changed = CacheKey(
        teacher_hash="t1", dataset_sha256="d1", temperature=3.0, top_k=None, seq_len=8
    )
    stale = TeacherCache(tmp_path / "cache", changed)
    assert "key_mismatch" in str(stale.invalidate_reason())
    assert "temperature" in str(stale.invalidate_reason())


@pytest.mark.security
def test_offline_dataset_is_never_downloaded(tmp_path: Path) -> None:
    """AC-161: a missing dataset fails locally instead of fetching anything."""
    from tensorcompact.benchmarks.quality import evaluate_local
    from tensorcompact.core.errors import DatasetUnavailableError

    with pytest.raises(DatasetUnavailableError):
        evaluate_local(torch.nn.Linear(2, 2), tokenizer=None, dataset_path=tmp_path / "missing")


@pytest.mark.unit
def test_mpo_slower_flag_and_no_acceleration_claim() -> None:
    """AC-076: a slower MPO is reported truthfully and never sold as faster."""
    from tensorcompact.benchmarks.metrics import (
        BenchmarkReport,
        LatencyMetrics,
        SizeMetrics,
    )

    report = BenchmarkReport(
        run_id="fixture",
        original=SizeMetrics(params=1000, bytes_on_disk=4000),
        compressed=SizeMetrics(params=400, bytes_on_disk=1600),
        latency={
            "original": LatencyMetrics(prefill_ms=1.0),
            "compressed": LatencyMetrics(prefill_ms=1.2),
        },
        mpo_slower_than_dense=True,
    )
    payload = report.to_json()
    assert payload["mpo_slower_than_dense"] is True
    text = render_markdown(report)
    assert "slower than dense" in text.lower()
    assert "mpo is faster" not in text.lower()
