"""Layer replacement and the end-to-end compression entry point (SPEC §3 F-12)."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from tensorcompact.core.errors import UnsupportedArchitectureError
from tensorcompact.core.provenance import sha256_tensors
from tensorcompact.math.activation_aware import activation_aware_mpo
from tensorcompact.math.mpo_linear import MPOLinear
from tensorcompact.math.svd_decomposer import RankSpec, tt_svd
from tensorcompact.math.tensorize import from_factors
from tensorcompact.optimizer.plan import CompressionPlan
from tensorcompact.serialization.manifest import Manifest
from tensorcompact.serialization.serializer import save_compressed_model
from tensorcompact.surgeon.layer_adapters import ProjectionRef, discover_projections


@dataclass
class LayerOutcome:
    name: str
    action: str
    method: str | None
    params_before: int
    params_after: int
    relative_error: float | None
    weighted_error: float | None
    seconds: float


@dataclass
class CompressionResult:
    manifest: Manifest
    outcomes: list[LayerOutcome] = field(default_factory=list)
    total_params_before: int = 0
    total_params_after: int = 0
    seconds: float = 0.0
    source_hash: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "layers": [o.__dict__ for o in self.outcomes],
            "layers_compressed": sum(1 for o in self.outcomes if o.action == "compress"),
            "total_params_before": self.total_params_before,
            "total_params_after": self.total_params_after,
            "parameter_reduction": 1.0 - self.total_params_after / self.total_params_before
            if self.total_params_before
            else 0.0,
            "seconds": self.seconds,
            "source_hash": self.source_hash,
            "warnings": self.warnings,
        }


def _module_by_name(model: torch.nn.Module, name: str) -> torch.nn.Module | None:
    for module_name, module in model.named_modules():
        if module_name == name:
            return module
    return None


def _parent_of(model: torch.nn.Module, name: str) -> tuple[torch.nn.Module, str]:
    parts = name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def replace_module(model: torch.nn.Module, dotted_name: str, new_module: torch.nn.Module) -> None:
    """Swap a child module by dotted name, preserving the parent structure."""
    parent, attr = _parent_of(model, dotted_name)
    setattr(parent, attr, new_module)


def _build_mpo(
    module: torch.nn.Linear, layer_plan: Any, covariance: torch.Tensor | None
) -> tuple[MPOLinear, Any]:
    weight = module.weight.detach()
    shape = from_factors(
        tuple(layer_plan.out_factors),
        tuple(layer_plan.in_factors),
        int(weight.shape[0]),
        int(weight.shape[1]),
    )
    max_rank = int(layer_plan.rank.max_rank) if layer_plan.rank else 16
    spec = RankSpec(policy="fixed", max_rank=max_rank)
    if covariance is not None:
        result = activation_aware_mpo(
            weight.float(),
            covariance.to(weight.device),
            shape,
            spec,
            regularization=1e-5,
        )
    else:
        result = tt_svd(weight.float(), shape, spec)
    layer = MPOLinear(
        result.cores,
        shape,
        module.bias.detach() if getattr(module, "bias", None) is not None else None,
        method=result.method,
    )
    return layer, result


def compress_model(
    model: torch.nn.Module,
    plan: CompressionPlan,
    out: Path,
    *,
    config: dict[str, Any] | None = None,
    in_place: bool = False,
    activations: dict[str, torch.Tensor] | None = None,
    model_architecture: str = "synthetic",
    seed: int = 0,
    source_dir: Path | None = None,
) -> CompressionResult:
    """Apply ``plan`` to ``model`` and write a verified artifact.

    ``in_place=False`` (default) operates on a deep copy: the caller's model is
    never modified (AC-101).
    """
    start = time.perf_counter()
    target = model if in_place else copy.deepcopy(model)
    target.eval()
    source_hash = sha256_tensors(p.detach() for p in model.parameters())

    refs: dict[str, ProjectionRef] = {}
    adapter_refs: list[ProjectionRef] = []
    if config is not None and "model_type" in config:
        from types import SimpleNamespace

        _adapter, adapter_refs = discover_projections(target, SimpleNamespace(**config))
        refs = {ref.layer_name: ref for ref in adapter_refs}

    outcomes: list[LayerOutcome] = []
    before = sum(int(p.numel()) for p in target.parameters())

    for layer_plan in plan.layers:
        module = _module_by_name(target, layer_plan.name)
        if module is None and layer_plan.name in refs:
            module = refs[layer_plan.name].module
        if not isinstance(module, torch.nn.Linear):
            outcomes.append(LayerOutcome(layer_plan.name, "skip", None, 0, 0, None, None, 0.0))
            continue
        params_before = int(module.weight.numel())
        if layer_plan.action == "skip":
            outcomes.append(
                LayerOutcome(
                    layer_plan.name, "skip", None, params_before, params_before, None, None, 0.0
                )
            )
            continue
        layer_start = time.perf_counter()
        covariance = activations.get(layer_plan.name) if activations else None
        mpo, result = _build_mpo(module, layer_plan, covariance)
        replace_module(target, layer_plan.name, mpo)
        bias_params = int(mpo.bias.numel()) if getattr(mpo, "bias", None) is not None else 0
        params_after = int(mpo.weight_numel) + bias_params
        outcomes.append(
            LayerOutcome(
                layer_plan.name,
                "compress",
                result.method,
                params_before,
                params_after,
                result.relative_error,
                result.weighted_relative_error,
                time.perf_counter() - layer_start,
            )
        )

    after = sum(int(p.numel()) for p in target.parameters())
    manifest = save_compressed_model(
        target,
        out,
        config=config,
        model_architecture=model_architecture,
        seed=seed,
        source_dir=source_dir,
    )
    return CompressionResult(
        manifest=manifest,
        outcomes=outcomes,
        total_params_before=before,
        total_params_after=after,
        seconds=time.perf_counter() - start,
        source_hash=source_hash,
    )


def assert_supported(model: torch.nn.Module, config: Any) -> None:
    if not hasattr(config, "model_type"):
        raise UnsupportedArchitectureError(
            f"{type(model).__name__} exposes no model_type; cannot select an adapter"
        )


def eligible_layers(model: torch.nn.Module, config: Any) -> dict[str, torch.nn.Module]:
    _adapter, refs = discover_projections(model, config)
    return {ref.layer_name: ref.module for ref in refs}
