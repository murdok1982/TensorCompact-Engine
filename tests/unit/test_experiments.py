"""Experiment tracking, resume guards and comparison (AC-150..AC-154)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorcompact.core.errors import IncompatibleResumeError
from tensorcompact.experiments.config_registry import ConfigRegistry
from tensorcompact.experiments.experiment_tracker import ExperimentTracker
from tensorcompact.experiments.reproducibility import reproducibility_record
from tensorcompact.experiments.results_store import compare, load_runs


@pytest.mark.unit
def test_run_directory_has_required_files(tmp_path: Path) -> None:
    tracker = ExperimentTracker(tmp_path / "runs")
    record = tracker.start("compress", config={"a": 1}, seed=3)
    directory = record.directory
    assert (directory / "run.json").is_file()
    assert (directory / "environment.json").is_file()
    assert (directory / "config.yaml").is_file()

    tracker.write_metrics(record, {"perplexity": 12.5, "params": 1000})
    metrics = json.loads((directory / "metrics.json").read_text())
    assert metrics["perplexity"] == 12.5


@pytest.mark.unit
def test_run_ids_do_not_collide(tmp_path: Path) -> None:
    tracker = ExperimentTracker(tmp_path / "runs")
    a = tracker.start("seed", config={"a": 1})
    b = tracker.start("seed", config={"a": 1})
    assert a.run_id != b.run_id


@pytest.mark.unit
def test_environment_fingerprint_fields(tmp_path: Path) -> None:
    record = reproducibility_record(7, dtype="float32")
    env = record["environment"]
    for key in ("python", "torch", "device", "machine"):
        assert key in env
    assert record["seed"] == 7
    assert record["notes"]


@pytest.mark.unit
def test_nan_metric_is_refused(tmp_path: Path) -> None:
    tracker = ExperimentTracker(tmp_path / "runs")
    record = tracker.start("x")
    with pytest.raises(ValueError):
        tracker.write_metrics(record, {"perplexity": float("nan")})


@pytest.mark.unit
def test_resume_of_missing_run_raises(tmp_path: Path) -> None:
    tracker = ExperimentTracker(tmp_path / "runs")
    with pytest.raises(IncompatibleResumeError):
        tracker.resume("does-not-exist")


@pytest.mark.unit
def test_config_registry_detects_mismatch(tmp_path: Path) -> None:
    registry = ConfigRegistry(tmp_path / "configs")
    digest = registry.store({"lr": 1e-4})
    assert registry.load(digest[:12])["lr"] == 1e-4
    registry.verify({"lr": 1e-4}, digest)
    with pytest.raises(IncompatibleResumeError):
        registry.verify({"lr": 1e-3}, digest)


@pytest.mark.unit
def test_comparison_reports_and_flags(tmp_path: Path) -> None:
    tracker = ExperimentTracker(tmp_path / "runs")
    for value in (10.0, 11.0):
        record = tracker.start("evaluate", config={"v": value})
        tracker.write_metrics(
            record, {"perplexity": value, "params": int(value * 10), "bytes": 100}
        )
    runs = load_runs(tmp_path / "runs")
    assert len(runs) == 2
    comparison = compare(tmp_path / "runs")
    assert comparison.rows
    table = comparison.to_table()
    assert "run" in table


@pytest.mark.unit
def test_pareto_analysis_over_runs(tmp_path: Path) -> None:
    from tensorcompact.experiments.pareto_analyzer import best_tradeoffs

    tracker = ExperimentTracker(tmp_path / "runs")
    for ppl, params in ((5.0, 900), (8.0, 300), (12.0, 100)):
        record = tracker.start("bench", config={"p": params})
        tracker.write_metrics(record, {"perplexity": ppl, "params": params, "bytes": params * 4})
    front = best_tradeoffs(load_runs(tmp_path / "runs"))
    assert front
