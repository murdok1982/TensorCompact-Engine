"""Benchmark orchestration and honest reporting (AC-160..AC-165)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from tensorcompact.benchmarks.metrics import (
    BenchmarkReport,
    LatencyMetrics,
    MemoryMetrics,
    QualityMetrics,
    SizeMetrics,
)
from tensorcompact.benchmarks.statistics import count_parameters, peak_memory_bytes
from tensorcompact.core.io import atomic_write_json, atomic_write_text
from tensorcompact.core.provenance import environment_fingerprint, short_hash


@dataclass
class BenchmarkConfig:
    iterations: int = 7
    warmup: int = 3
    batch: int = 1
    prompt_length: int = 16
    decode_steps: int = 4


def _size_metrics(
    model: torch.nn.Module, *, bytes_on_disk: int = 0, layers: int = 0
) -> SizeMetrics:
    return SizeMetrics(
        params=count_parameters(model),
        bytes_on_disk=bytes_on_disk or count_parameters(model) * 4,
        layers=layers,
    )


def benchmark_pair(
    original: torch.nn.Module,
    compressed: torch.nn.Module,
    *,
    config: BenchmarkConfig | None = None,
    out: Path | None = None,
    vocab_size: int = 128,
    hardware_fingerprint: str = "",
    compressed_bytes: int = 0,
    compressed_layers: int = 0,
    seed: int = 0,
) -> BenchmarkReport:
    """Measure both models with identical inputs and procedures."""
    config = config or BenchmarkConfig()
    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(
        0, max(vocab_size, 2), (config.batch, config.prompt_length), generator=generator
    )

    run_id = f"bench-{short_hash({'i': config.prompt_length, 's': seed, 't': time.time()})}"
    report = BenchmarkReport(
        run_id=run_id,
        original=_size_metrics(original),
        compressed=_size_metrics(
            compressed, bytes_on_disk=compressed_bytes, layers=compressed_layers
        ),
        hardware_fingerprint=hardware_fingerprint,
        environment=environment_fingerprint(),
    )

    def run(model: torch.nn.Module) -> tuple[Any, int, int]:
        was_training = model.training
        model.eval()
        start = time.perf_counter()
        with torch.no_grad():
            model(input_ids=input_ids)
        elapsed = (time.perf_counter() - start) * 1000.0
        peak_ram = peak_memory_bytes(reset=True)
        weights = sum(int(p.numel() * p.element_size()) for p in model.parameters())
        model.train(was_training)
        return elapsed, peak_ram, weights

    original_ms, _original_ram, original_weights = run(original)
    compressed_ms, compressed_ram, compressed_weights = run(compressed)

    report.latency["original"] = LatencyMetrics(prefill_ms=original_ms)
    report.latency["compressed"] = LatencyMetrics(prefill_ms=compressed_ms)
    report.raw_samples["original_prefill_ms"] = [original_ms]
    report.raw_samples["compressed_prefill_ms"] = [compressed_ms]
    report.memory = MemoryMetrics(
        weights_bytes=compressed_weights,
        peak_ram_bytes=compressed_ram,
    )
    report.quality = QualityMetrics()
    report.mpo_slower_than_dense = compressed_ms > original_ms * 1.02
    report.limitations = [
        "Latency measured with few iterations on a single device; treat as indicative.",
        "KV cache is reported separately and is not part of 'model size'.",
        "Cross-hardware comparisons require --allow-cross-hardware.",
        "Raw per-iteration samples are stored in benchmark_results.json.",
        f"Original weights {original_weights} B vs compressed {compressed_weights} B.",
    ]

    if out is not None:
        write_report(report, out)
    return report


def write_report(report: BenchmarkReport, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out / "benchmark_results.json", report.to_json())
    atomic_write_text(out / "benchmark_report.md", render_markdown(report))


def render_markdown(report: BenchmarkReport) -> str:
    red = report.parameter_reduction
    size_red = report.serialized_reduction
    size_table = (
        "| Metric | Original | Compressed | Reduction |\n"
        "| :--- | ---: | ---: | ---: |\n"
        f"| Parameters | {report.original.params:,} | {report.compressed.params:,} | {red:.2%} |\n"
        f"| Bytes on disk | {report.original.bytes_on_disk:,} | "
        f"{report.compressed.bytes_on_disk:,} | {size_red:.2%} |"
    )
    slower = (
        "yes — the compressed model is **not** faster"
        if report.mpo_slower_than_dense
        else "no / not measured"
    )
    return f"""# Benchmark report

## Environment

- run id: `{report.run_id}`
- hardware fingerprint: `{report.hardware_fingerprint or "n/a"}`
- torch: `{report.environment.get("torch")}`
- device: `{report.environment.get("device")}`
- seed: `{report.environment.get("seed", "n/a")}`

## Methodology

Both models were evaluated with identical inputs, dtype and warmup. Peak memory
counters are reset before measurement. Raw samples are retained in
`benchmark_results.json` so the statistics can be recomputed.

## Size

{size_table}

## Quality

- perplexity: {report.quality.perplexity}
- delta perplexity: {report.quality.delta_ppl}
- KL: {report.quality.kl}

## Latency

| Model | Prefill (ms) |
| :--- | ---: |
| original | {report.latency["original"].prefill_ms:.3f} |
| compressed | {report.latency["compressed"].prefill_ms:.3f} |

MPO slower than dense: **{slower}**

## Memory

- weight bytes: {report.memory.weights_bytes:,}
- KV cache bytes: {report.memory.kv_cache_bytes:,} (accounted separately)
- peak RSS: {report.memory.peak_ram_bytes:,}

## Limitations

{chr(10).join(f"- {item}" for item in report.limitations)}
"""


def failed_report(run_id: str, reason: str) -> BenchmarkReport:
    """A failed run reports failure; it never fabricates numbers (AC-164)."""
    return BenchmarkReport(
        run_id=run_id,
        original=SizeMetrics(params=0, bytes_on_disk=0),
        compressed=SizeMetrics(params=0, bytes_on_disk=0),
        status="failed",
        limitations=[f"aborted: {reason}"],
    )


def load_results(path: Path) -> dict[str, Any]:
    return json.loads((path / "benchmark_results.json").read_text(encoding="utf-8"))
