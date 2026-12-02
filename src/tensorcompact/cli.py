"""TensorCompact CLI: thin, fully-wired orchestration over the SDK (SPEC §7.6).

Every command validates arguments, calls exactly one SDK entry point, prints a
structured result and maps errors to the documented exit codes. No command
re-implements logic that lives in the library.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

from tensorcompact import __version__
from tensorcompact.core.config import ProfileConfig
from tensorcompact.core.errors import TensorCompactError
from tensorcompact.core.logging import configure_logging
from tensorcompact.core.provenance import environment_fingerprint
from tensorcompact.core.render import (
    heading,
    kv_block,
    render_empty,
    render_error,
    render_status_rows,
    status,
)
from tensorcompact.experiments.results_store import compare as compare_runs
from tensorcompact.hardware.hardware_detector import detect_hardware

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Adaptive tensor-network compression, healing and local inference for LLMs.",
)

STATE: dict[str, Any] = {"seed": 0, "offline": True, "log_level": "INFO", "log_format": "text"}


def _fail(exc: TensorCompactError) -> None:
    typer.echo(render_error(type(exc).__name__, str(exc), exc.hint, exc.exit_code), err=True)
    raise typer.Exit(exc.exit_code)


def _guard(fn: Any) -> Any:
    try:
        return fn()
    except TensorCompactError as exc:
        _fail(exc)


@app.callback()
def main(
    seed: int = typer.Option(0, "--seed", help="Master seed for every random stream."),
    offline: bool = typer.Option(True, "--offline/--online", help="Block network access."),
    log_level: str = typer.Option("INFO", "--log-level"),
    log_format: str = typer.Option("text", "--log-format", help="text or json"),
    workdir: Path = typer.Option(Path("."), "--workdir"),
    debug: bool = typer.Option(False, "--debug", help="Show tracebacks."),
    non_interactive: bool = typer.Option(False, "--non-interactive"),
) -> None:
    """Global options applied to every command."""
    STATE.update(
        {
            "seed": seed,
            "offline": offline,
            "log_level": log_level,
            "log_format": log_format,
            "workdir": workdir,
            "debug": debug,
            "non_interactive": non_interactive,
        }
    )
    configure_logging(level=log_level, fmt=log_format)
    if offline:
        from tensorcompact.security.offline_guard import install

        install()


@app.command()
def doctor(
    json_output: bool = typer.Option(False, "--json", help="Emit JSON instead of text."),
) -> None:
    """Report hardware and backend capabilities (never fails on missing features)."""
    profile = _guard(lambda: detect_hardware(workdir=STATE.get("workdir")))
    payload = profile.to_json()
    if json_output or STATE["log_format"] == "json":
        typer.echo(json.dumps(payload, indent=2, sort_keys=True))
        return
    typer.echo(heading("TensorCompact doctor"))
    typer.echo(
        kv_block(
            [
                ("version", __version__),
                ("cpu", profile.cpu.model or "unknown"),
                (
                    "cores",
                    f"{profile.cpu.physical_cores} physical / {profile.cpu.logical_cores} logical",
                ),
                ("ram total", f"{profile.memory.total_bytes / 2**30:.1f} GiB"),
                ("ram available", f"{profile.memory.available_bytes / 2**30:.1f} GiB"),
                ("disk free", f"{profile.disk.free_bytes / 2**30:.1f} GiB"),
                ("gpu", profile.gpu.reason or f"{len(profile.gpu.devices)} device(s)"),
            ]
        )
    )
    typer.echo("")
    typer.echo(
        render_status_rows(
            (name, cap.available, cap.reason or cap.version)
            for name, cap in sorted(profile.capabilities.items())
        )
    )
    typer.echo("")
    typer.echo(status("ok", "capabilities probed; missing features are reported, not invented"))


@app.command()
def inspect(
    model: Path = typer.Option(..., "--model", exists=True, help="Local model directory."),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Inspect a model directory without modifying anything."""
    from tensorcompact.surgeon.model_inspector import inspect_path

    report = _guard(lambda: inspect_path(model))
    if json_output:
        typer.echo(json.dumps(report, indent=2, sort_keys=True))
        return
    typer.echo(heading(f"inspect {model}"))
    typer.echo(kv_block(sorted(report.items())))
    typer.echo("")
    typer.echo(status("ok", "read-only inspection complete"))


@app.command()
def profile(
    model: Path = typer.Option(..., "--model", exists=True),
    calib: Path = typer.Option(
        ..., "--calib", exists=True, help="Local JSONL/text calibration set."
    ),
    out: Path = typer.Option(..., "--out", help="Where to write sensitivity_report.json."),
    ranks: str = typer.Option("4,8,16", "--ranks"),
    seq_len: int = typer.Option(64, "--seq-len"),
    max_samples: int = typer.Option(8, "--max-samples"),
    resume: bool = typer.Option(True, "--resume/--no-resume"),
) -> None:
    """Measure per-layer sensitivity to compression ranks."""
    from tensorcompact.integrations.datasets import encode_dataset, load_dataset
    from tensorcompact.integrations.transformers_adapter import load_local_model
    from tensorcompact.profiler.sensitivity import profile_sensitivity
    from tensorcompact.profiler.sensitivity_report import save_report
    from tensorcompact.surgeon.layer_adapters import discover_projections

    def run() -> dict[str, Any]:
        config = ProfileConfig(
            ranks=tuple(int(r) for r in ranks.split(",") if r.strip()),
            seq_len=seq_len,
            max_samples=max_samples,
        )
        hw = detect_hardware(workdir=STATE["workdir"])
        loaded_model, tokenizer, cfg_dict = load_local_model(model)
        if tokenizer is None:
            raise TensorCompactError(
                "model directory has no tokenizer", hint="Provide tokenizer files."
            )
        from types import SimpleNamespace

        cfg = SimpleNamespace(**cfg_dict)
        _adapter, refs = discover_projections(loaded_model, cfg)
        layers = {ref.layer_name: ref.module for ref in refs}
        dataset = load_dataset(calib, seed=STATE["seed"], max_samples=max_samples)
        batches = [
            {
                "input_ids": __import__("torch").tensor(
                    [row["input_ids"]], dtype=__import__("torch").long
                )
            }
            for row in encode_dataset(dataset, tokenizer, seq_len=seq_len, max_samples=max_samples)
        ]
        report = profile_sensitivity(
            loaded_model,
            batches,
            layers,
            config=config,
            seed=STATE["seed"],
            checkpoint_path=(out.parent / f".{out.stem}.checkpoint.json") if resume else None,
            model_info={"id": str(model), "revision": None, "hash": None},
            dataset_info={"path": str(calib), "sha256": dataset.sha256, "samples": len(dataset)},
            hardware={"fingerprint": hw.fingerprint()},
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        digest = save_report(report, out)
        return {
            "report": str(out),
            "sha256": digest,
            "layers": len(report.curves),
            "baseline_perplexity": report.baseline.get("perplexity"),
        }

    result = _guard(run)
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@app.command()
def plan(
    sensitivity: Path = typer.Option(..., "--sensitivity", exists=True),
    out: Path = typer.Option(..., "--out"),
    target_reduction: float = typer.Option(0.5, "--target-reduction"),
    objective: str = typer.Option("balanced", "--objective"),
    max_delta_ppl: float = typer.Option(0.1, "--max-delta-ppl"),
) -> None:
    """Turn a sensitivity report into a deterministic compression plan."""
    from tensorcompact.optimizer.budget_allocator import allocate
    from tensorcompact.optimizer.compression_search import build_option_map, candidate_count
    from tensorcompact.optimizer.plan import dump_plan
    from tensorcompact.profiler.sensitivity_report import load_report

    def run() -> dict[str, Any]:
        report = load_report(sensitivity)
        options = build_option_map(report)
        if not options:
            from tensorcompact.core.errors import ConfigValidationError

            raise ConfigValidationError(
                "sensitivity report contains no usable probes",
                hint="Re-run profile with at least one probed rank per layer.",
            )
        alloc = allocate(
            options,
            target_reduction=target_reduction,
            max_delta_ppl=max_delta_ppl,
            objective=objective,  # type: ignore[arg-type]
            seed=STATE["seed"],
            sensitivity_sha256=__import__(
                "tensorcompact.core.provenance", fromlist=["sha256_file"]
            ).sha256_file(sensitivity),
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        digest = dump_plan(alloc.plan, out)
        return {
            "plan": str(out),
            "plan_id": alloc.plan.plan_id,
            "sha256": digest,
            "parameter_reduction": alloc.plan.summary.parameter_reduction,
            "layers": len(alloc.plan.layers),
            "candidates": candidate_count(options),
        }

    result = _guard(run)
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@app.command()
def compress(
    model: Path = typer.Option(..., "--model", exists=True),
    plan_path: Path = typer.Option(..., "--plan", exists=True),
    out: Path = typer.Option(..., "--out"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Apply a compression plan and write a verified artifact."""
    from tensorcompact.integrations.transformers_adapter import load_local_model
    from tensorcompact.optimizer.plan import load_plan
    from tensorcompact.surgeon.model_surgeon import compress_model

    def run() -> dict[str, Any]:
        plan_obj = load_plan(plan_path)
        if dry_run:
            return {
                "dry_run": True,
                "plan_id": plan_obj.plan_id,
                "layers": len(plan_obj.layers),
                "parameter_reduction": plan_obj.summary.parameter_reduction,
                "note": "no artifact written",
            }
        loaded_model, _tokenizer, cfg_dict = load_local_model(model)
        result = compress_model(
            loaded_model,
            plan_obj,
            out,
            config=cfg_dict,
            model_architecture=str(cfg_dict.get("model_type", "unknown")),
            seed=STATE["seed"],
            source_dir=model,
        )
        return result.to_json()

    result = _guard(run)
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@app.command()
def heal(
    model: Path = typer.Option(..., "--model", exists=True),
    data: Path = typer.Option(..., "--data", exists=True),
    out: Path = typer.Option(..., "--out"),
    teacher: Path = typer.Option(None, "--teacher"),
    mode: str = typer.Option("sft", "--mode"),
    steps: int = typer.Option(8, "--steps"),
) -> None:
    """Recover quality with SFT or logit distillation."""
    from tensorcompact.core.config import HealingConfig
    from tensorcompact.healing.healer import heal as heal_fn
    from tensorcompact.integrations.datasets import encode_dataset, load_dataset
    from tensorcompact.integrations.transformers_adapter import load_local_model

    def run() -> dict[str, Any]:
        import torch

        student, tokenizer, _cfg = load_local_model(model)
        if tokenizer is None:
            raise TensorCompactError(
                "tokenizer missing", hint="Provide tokenizer files in the model dir."
            )
        dataset = load_dataset(data, seed=STATE["seed"], max_samples=4)
        batches = [
            {"input_ids": torch.tensor([row["input_ids"]], dtype=torch.long)}
            for row in encode_dataset(dataset, tokenizer, seq_len=64, max_samples=4)
        ]
        teacher_model = None
        if teacher is not None:
            teacher_model, _t, _c = load_local_model(teacher)
        config = HealingConfig(mode=mode, max_steps=steps)  # type: ignore[arg-type]
        result = heal_fn(student, teacher_model, batches, batches, config, out=out / ".healing")
        out.mkdir(parents=True, exist_ok=True)
        (out / "healing_result.json").write_text(json.dumps(result.to_json(), indent=2))
        return result.to_json()

    result = _guard(run)
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@app.command()
def quantize(
    model: Path = typer.Option(..., "--model", exists=True),
    out: Path = typer.Option(..., "--out"),
    precision: str = typer.Option("int8", "--precision"),
    backend: str = typer.Option("torch_reference", "--backend"),
) -> None:
    """Apply a hybrid precision policy to a compressed artifact."""
    from tensorcompact.core.config import QuantPolicy
    from tensorcompact.quantizer.hybrid_quant import apply_policy
    from tensorcompact.serialization.loader import load_compressed_model
    from tensorcompact.serialization.serializer import save_compressed_model

    def run() -> dict[str, Any]:
        import torch

        loaded = load_compressed_model(model)

        def attach(parent: torch.nn.Module, leaf: str, module: torch.nn.Module) -> None:
            try:
                parent.add_module(leaf, module)
            except (KeyError, AttributeError) as exc:
                raise TensorCompactError(
                    f"cannot attach layer {leaf!r} to the module tree",
                    hint="The artifact declares a name that collides with a module attribute.",
                ) from exc

        # Rebuild the module tree so dotted names survive quantization and the
        # new manifest describes exactly the tensors that will be written.
        container = torch.nn.Module()
        for layer_name in loaded.layer_names():
            node = container
            parts = layer_name.split(".")
            for part in parts[:-1]:
                child = node._modules.get(part)
                if child is None:
                    child = torch.nn.Module()
                    attach(node, part, child)
                node = child
            attach(node, parts[-1], loaded.materialise(layer_name))

        policy = QuantPolicy(dense_default=precision)  # type: ignore[arg-type]
        result = apply_policy(container, policy, backend=backend)
        manifest = save_compressed_model(
            container,
            out,
            config=loaded.config or None,
            model_architecture=loaded.manifest.model_architecture,
            seed=loaded.manifest.provenance.seed,
        )
        payload = result.to_json()
        payload["output"] = str(out)
        payload["layers_saved"] = len(manifest.layers)
        payload["quantized_layers"] = len(manifest.quantization or {})
        return payload

    result = _guard(run)
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@app.command()
def evaluate(
    model: Path = typer.Option(..., "--model", exists=True),
    dataset: Path = typer.Option(..., "--dataset", exists=True),
    out: Path = typer.Option(None, "--out"),
) -> None:
    """Measure perplexity on a local corpus."""
    from tensorcompact.benchmarks.quality import evaluate_local
    from tensorcompact.integrations.transformers_adapter import load_local_model

    def run() -> dict[str, Any]:
        loaded_model, tokenizer, _cfg = load_local_model(model)
        if tokenizer is None:
            raise TensorCompactError("tokenizer missing", hint="Provide tokenizer files.")
        report = evaluate_local(loaded_model, tokenizer, dataset, offline=STATE["offline"])
        payload = report.to_json()
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    result = _guard(run)
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@app.command()
def bench(
    original: Path = typer.Option(..., "--original", exists=True),
    compressed: Path = typer.Option(..., "--compressed", exists=True),
    out: Path = typer.Option(..., "--out"),
) -> None:
    """Benchmark an original model against a compressed artifact."""
    from tensorcompact.benchmarks.harness import BenchmarkConfig, benchmark_pair
    from tensorcompact.integrations.transformers_adapter import load_local_model
    from tensorcompact.runtime.execution_engine import build_runtime_model
    from tensorcompact.serialization.loader import load_compressed_model

    def run() -> dict[str, Any]:
        base, _tok, _cfg = load_local_model(original)
        runtime = build_runtime_model(compressed, base, loader=load_compressed_model)
        report = benchmark_pair(
            base,
            runtime.model,
            config=BenchmarkConfig(),
            out=out,
            seed=STATE["seed"],
            compressed_bytes=runtime.loaded.stats()["bytes"],
            compressed_layers=runtime.loaded.stats()["layers"],
        )
        return report.to_json()

    result = _guard(run)
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@app.command()
def compare(
    runs: Path = typer.Option(Path("runs"), "--runs", exists=True),
    allow_cross_hardware: bool = typer.Option(False, "--allow-cross-hardware"),
) -> None:
    """Compare recorded runs and flag non-comparable ones."""
    result = _guard(lambda: compare_runs(runs, allow_cross_hardware=allow_cross_hardware))
    typer.echo(result.to_table())
    for warning in result.warnings:
        typer.echo(status("warn", warning), err=True)


@app.command()
def resume(
    run_id: str = typer.Option(..., "--run-id"),
    workdir: Path = typer.Option(Path("runs"), "--workdir"),
) -> None:
    """Show how to resume an interrupted run."""
    from tensorcompact.experiments.experiment_tracker import ExperimentTracker

    record = _guard(lambda: ExperimentTracker(workdir).resume(run_id))
    typer.echo(
        kv_block(
            [
                ("run", record.run_id),
                ("command", record.command),
                ("config", record.config_sha256[:16]),
                ("resume hint", f"tensorcompact {record.command} --workdir {workdir}"),
            ]
        )
    )


@app.command()
def verify(
    model: Path = typer.Option(..., "--model", exists=True),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Verify artifact integrity (exit 3 on tampering)."""
    from tensorcompact.serialization.loader import verify_model_integrity

    report = _guard(lambda: verify_model_integrity(model))
    if json_output:
        typer.echo(json.dumps(report.to_json(), indent=2, sort_keys=True))
        return
    typer.echo(status("ok", f"{report.files_checked} file(s) verified, {report.total_bytes} bytes"))


@app.command()
def serve(
    model: Path = typer.Option(..., "--model", exists=True),
    base_model: Path = typer.Option(
        ...,
        "--base-model",
        exists=True,
        help="Local model directory the artifact was compressed from (embeddings/norms/head).",
    ),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
    token: str = typer.Option(None, "--token"),
    allow_remote: bool = typer.Option(False, "--allow-remote"),
) -> None:
    """Serve a compressed model over a loopback-only HTTP endpoint (real inference)."""
    from tensorcompact.runtime.serving import serve as serve_fn
    from tensorcompact.serialization.loader import load_compressed_model

    def run() -> None:
        if host not in {"127.0.0.1", "localhost", "::1"} and not (allow_remote and token):
            raise TensorCompactError(
                "refusing to bind a non-loopback address without --allow-remote and --token",
                hint="Use 127.0.0.1, or pass both --allow-remote and --token.",
            )
        serve_fn(
            load_compressed_model(model),
            base_model=base_model,
            host=host,
            port=port,
            token=token,
            allow_remote=allow_remote,
        )

    _guard(run)
    typer.echo(render_empty("server stopped", "tensorcompact doctor"))


@app.command()
def version() -> None:
    """Print version and environment fingerprint."""
    typer.echo(
        json.dumps({"version": __version__, **environment_fingerprint()}, indent=2, sort_keys=True)
    )


@app.command(hidden=True)
def selftest() -> None:
    """Internal smoke check used by CI."""
    typer.echo(status("ok", f"tensorcompact {__version__} importable"))


if __name__ == "__main__":  # pragma: no cover
    app()
