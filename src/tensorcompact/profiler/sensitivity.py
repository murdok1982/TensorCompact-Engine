"""Sensitivity sweep: Delta-PPL and KL per (layer, rank) (SPEC §3 F-10).

The sweep is resumable and never invents a value for a rank it did not probe:
untested cells are ``None`` with ``reason="not_probed"``.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from tensorcompact.core.config import ProfileConfig
from tensorcompact.core.errors import IncompatibleResumeError
from tensorcompact.core.provenance import sha256_json, sha256_tensor
from tensorcompact.math.shape_optimizer import search
from tensorcompact.math.svd_decomposer import RankSpec, reconstruct_from_cores, tt_svd
from tensorcompact.math.tensorize import crop
from tensorcompact.profiler.evaluation import (
    collect_logits,
    evaluate_perplexity,
    kl_between,
)
from tensorcompact.profiler.layer_hooks import patched_weight
from tensorcompact.profiler.sensitivity_report import (
    Curve,
    Probe,
    SensitivityReport,
    make_report,
    read_checkpoint_header,
    write_checkpoint,
)


@dataclass
class SweepState:
    completed: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def key(layer: str, rank: int) -> str:
        return f"{layer}@{rank}"


def _sweep_signature(
    config: ProfileConfig, layers: Mapping[str, torch.nn.Module], seed: int
) -> str:
    weights: dict[str, str] = {}
    for name, module in layers.items():
        weight = getattr(module, "weight", None)
        if weight is not None:
            weights[name] = sha256_tensor(weight.detach())
    return sha256_json({"seed": seed, "config": config.model_dump(mode="json"), "weights": weights})


def _projection_of(layer_name: str) -> str:
    for projection in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        if projection in layer_name:
            return projection
    return layer_name.rsplit(".", 1)[-1]


def _decompose_layer(weight: torch.Tensor, rank: int) -> tuple[torch.Tensor, float, Any]:
    cand = search(
        int(weight.shape[0]),
        int(weight.shape[1]),
        orders=(2, 3),
        max_rank=rank,
    )
    spec = RankSpec(policy="fixed", max_rank=rank)
    result = tt_svd(weight.detach().float(), cand.selected.shape, spec)
    approx = crop(reconstruct_from_cores(result.cores, cand.selected.shape), cand.selected.shape)
    return approx, result.relative_error, cand.selected


def profile_sensitivity(
    model: torch.nn.Module,
    batches: list[dict[str, torch.Tensor]],
    layers: Mapping[str, torch.nn.Module],
    *,
    config: ProfileConfig,
    seed: int = 0,
    checkpoint_path: Path | None = None,
    model_info: dict[str, Any] | None = None,
    dataset_info: dict[str, Any] | None = None,
    hardware: dict[str, Any] | None = None,
) -> SensitivityReport:
    """Probe every layer over the rank grid and build a report."""
    baseline = evaluate_perplexity(model, batches)
    reference_logits = collect_logits(model, batches)
    signature = _sweep_signature(config, layers, seed)
    stored_signature, completed = (
        read_checkpoint_header(checkpoint_path) if checkpoint_path else (None, {})
    )
    if stored_signature and stored_signature != signature:
        raise IncompatibleResumeError(
            "checkpoint was produced by a different sweep configuration or model",
            hint="Discard the checkpoint or rerun with the original config/seed.",
            context={"checkpoint": stored_signature, "current": signature},
        )
    state = SweepState(completed)

    curves: list[Curve] = []
    for layer_name, module in layers.items():
        weight = getattr(module, "weight", None)
        if weight is None or weight.dim() != 2:
            continue
        curve = Curve(
            layer=layer_name,
            projection=_projection_of(layer_name),
            source_shape=(int(weight.shape[0]), int(weight.shape[1])),
        )
        for rank in config.ranks:
            key = SweepState.key(layer_name, rank)
            if key in state.completed:
                curve.probes.append(Probe.model_validate(state.completed[key]))
                continue
            approx, rel_error, _shape = _decompose_layer(weight, rank)
            with patched_weight(module, approx):
                evaluation = evaluate_perplexity(model, batches)
                logits = collect_logits(model, batches)
            probe = Probe(
                rank=rank,
                relative_error=rel_error,
                delta_ppl=evaluation.perplexity - baseline.perplexity,
                kl=kl_between(reference_logits, logits),
            )
            curve.probes.append(probe)
            state.completed[key] = probe.model_dump()
            if checkpoint_path:
                write_checkpoint(checkpoint_path, state.completed, signature)
        curves.append(curve)

    return make_report(
        model=model_info or {"id": "local", "revision": None, "hash": None},
        dataset=dataset_info or {"path": "unknown", "sha256": "unknown", "samples": len(batches)},
        seed=seed,
        baseline={
            "perplexity": baseline.perplexity,
            "tokens": baseline.n_tokens,
            "batches": baseline.batches,
        },
        curves=curves,
        config=config.model_dump(mode="json"),
        hardware=hardware,
    )


def probe_signature(report: SensitivityReport) -> str:
    """Config hash used by the resume guard (AC-087)."""
    return sha256_json(
        {
            "model": report.model,
            "dataset": report.dataset,
            "config": report.config,
            "seed": report.seed,
        }
    )


def summarise(report: SensitivityReport) -> str:
    lines = [f"baseline perplexity: {report.baseline.get('perplexity'):.4f}"]
    for curve in report.curves:
        worst = max(curve.probes, key=lambda p: p.delta_ppl or 0.0, default=None)
        if worst and worst.delta_ppl is not None:
            lines.append(
                f"{curve.layer} [{curve.projection}] rank {worst.rank}: "
                f"dPPL={worst.delta_ppl:+.4f} KL={worst.kl:.4f}"
            )
    return "\n".join(lines)


def elapsed(fn: Any, *args: Any, **kwargs: Any) -> tuple[Any, float]:
    start = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - start
