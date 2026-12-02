"""CLI contract: help, doctor, exit codes, dry-run (AC-170..AC-178)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tensorcompact.cli import app

runner = CliRunner()

COMMANDS = [
    "doctor",
    "inspect",
    "profile",
    "plan",
    "compress",
    "heal",
    "quantize",
    "evaluate",
    "bench",
    "compare",
    "resume",
    "verify",
    "serve",
    "version",
]


@pytest.mark.integration
@pytest.mark.parametrize("command", COMMANDS)
def test_help_for_every_command(command: str) -> None:
    result = runner.invoke(app, [command, "--help"])
    assert result.exit_code == 0, result.output
    assert "Usage" in result.output or "usage" in result.output.lower()


@pytest.mark.integration
def test_root_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("doctor", "compress", "verify"):
        assert command in result.output


@pytest.mark.integration
def test_doctor_succeeds_without_gpu() -> None:
    result = runner.invoke(app, ["doctor", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["schema_version"] == "1.0"
    assert payload["cpu"]["logical_cores"] >= 1
    if not payload["gpu"]["devices"]:
        assert payload["gpu"]["reason"] == "cuda_unavailable"


@pytest.mark.integration
def test_missing_path_exits_2(tmp_path: Path) -> None:
    result = runner.invoke(app, ["inspect", "--model", str(tmp_path / "nope")])
    assert result.exit_code == 2


@pytest.mark.integration
def test_bad_artifact_exits_3(tmp_path: Path) -> None:
    bad = tmp_path / "artifact"
    bad.mkdir()
    (bad / "manifest.json").write_text("{}")
    result = runner.invoke(app, ["verify", "--model", str(bad)])
    assert result.exit_code == 3


@pytest.mark.integration
def test_verify_good_artifact(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, _ = compressed_artifact
    result = runner.invoke(app, ["verify", "--model", str(artifact), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["verified"] is True


@pytest.mark.integration
def test_compress_dry_run_writes_nothing(tmp_path: Path, synthetic_report) -> None:  # type: ignore[no-untyped-def]
    from tensorcompact.optimizer.budget_allocator import allocate
    from tensorcompact.optimizer.compression_search import build_option_map
    from tensorcompact.optimizer.plan import dump_plan

    allocation = allocate(
        build_option_map(synthetic_report), target_reduction=0.3, max_delta_ppl=0.5
    )
    plan_path = tmp_path / "plan.yaml"
    dump_plan(allocation.plan, plan_path)

    source = tmp_path / "model"
    source.mkdir()
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "compress",
            "--model",
            str(source),
            "--plan",
            str(plan_path),
            "--out",
            str(out),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["dry_run"] is True
    assert not out.exists()


@pytest.mark.integration
def test_inspect_real_model_dir(tiny_saved_model) -> None:  # type: ignore[no-untyped-def]
    result = runner.invoke(app, ["inspect", "--model", str(tiny_saved_model), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["model_type"] == "qwen2"


@pytest.mark.integration
def test_plan_requires_probes(tmp_path: Path) -> None:
    from tensorcompact.profiler.sensitivity_report import make_report, save_report

    empty = make_report(
        model={"id": "x"},
        dataset={"path": "none"},
        seed=0,
        baseline={"perplexity": 1.0},
        curves=[],
        config={},
    )
    path = tmp_path / "sens.json"
    save_report(empty, path)
    result = runner.invoke(
        app, ["plan", "--sensitivity", str(path), "--out", str(tmp_path / "p.yaml")]
    )
    assert result.exit_code == 2


@pytest.mark.integration
def test_compress_delegates_to_the_sdk(tmp_path: Path, synthetic_report, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """AC-178: the CLI is a thin wrapper over the SDK, not a reimplementation."""
    from types import SimpleNamespace

    import torch

    from tensorcompact.optimizer.budget_allocator import allocate
    from tensorcompact.optimizer.compression_search import build_option_map
    from tensorcompact.optimizer.plan import dump_plan

    allocation = allocate(
        build_option_map(synthetic_report), target_reduction=0.3, max_delta_ppl=0.5
    )
    plan_path = tmp_path / "plan.yaml"
    dump_plan(allocation.plan, plan_path)
    source = tmp_path / "model"
    source.mkdir()

    calls: dict[str, object] = {}

    def fake_load(path):  # type: ignore[no-untyped-def]
        return torch.nn.Linear(2, 2), None, {"model_type": "synthetic"}

    def fake_compress(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls["args"] = args
        return SimpleNamespace(to_json=lambda: {"delegated": True})

    monkeypatch.setattr(
        "tensorcompact.integrations.transformers_adapter.load_local_model", fake_load
    )
    monkeypatch.setattr("tensorcompact.surgeon.model_surgeon.compress_model", fake_compress)

    result = runner.invoke(
        app,
        [
            "compress",
            "--model",
            str(source),
            "--plan",
            str(plan_path),
            "--out",
            str(tmp_path / "o"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["delegated"] is True
    assert calls
