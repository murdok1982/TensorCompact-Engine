"""Structural inspection and eligibility (SPEC §3 F-12)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from tensorcompact.core.errors import ModelNotFoundError
from tensorcompact.hardware.hardware_profile import HardwareProfile
from tensorcompact.hardware.memory_estimator import assert_resources_available, estimate_resources
from tensorcompact.surgeon.layer_adapters import ProjectionRef, discover_projections, summary


@dataclass
class ModelReport:
    model_type: str
    num_blocks: int
    total_params: int
    eligible_params: int
    projections: list[dict[str, Any]] = field(default_factory=list)
    attention: dict[str, Any] = field(default_factory=dict)
    estimate: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "num_blocks": self.num_blocks,
            "total_params": self.total_params,
            "eligible_params": self.eligible_params,
            "eligible_fraction": self.eligible_params / self.total_params
            if self.total_params
            else 0.0,
            "projections": self.projections,
            "attention": self.attention,
            "estimate": self.estimate,
            "warnings": self.warnings,
        }


def inspect_model(
    model: torch.nn.Module,
    config: Any,
    *,
    profile: HardwareProfile | None = None,
    dtype: str = "float32",
    max_rank: int = 64,
    probe_refs: list[ProjectionRef] | None = None,
) -> ModelReport:
    """Inspect a loaded model; raises for unsupported architectures."""
    adapter, refs = discover_projections(model, config)
    if probe_refs is not None:
        refs = probe_refs
    total = sum(int(p.numel()) for p in model.parameters())
    eligible = sum(ref.params for ref in refs)
    largest = max((ref.params for ref in refs), default=0)

    report = ModelReport(
        model_type=str(getattr(config, "model_type", adapter.name)),
        num_blocks=len(adapter.blocks(model)),
        total_params=total,
        eligible_params=eligible,
        projections=[
            {
                "name": ref.layer_name,
                "projection": ref.projection,
                "block": ref.block_index,
                "shape": list(ref.shape),
                "params": ref.params,
            }
            for ref in refs
        ],
        attention=summary(config)["attention"],
    )

    estimate = estimate_resources(
        total_params=total,
        eligible_params=eligible,
        largest_layer_params=largest,
        dtype=dtype,
        max_rank=max_rank,
    )
    report.estimate = estimate.to_json()
    if profile is not None:
        try:
            assert_resources_available(estimate, profile)
        except Exception as exc:
            report.warnings.append(str(exc))
    return report


def inspect_path(path: Path) -> dict[str, Any]:
    """Static inspection without loading the model weights."""
    if not path.exists():
        raise ModelNotFoundError(f"model directory not found: {path}")
    import json

    config_path = path / "config.json"
    if not config_path.is_file():
        raise ModelNotFoundError(f"{path} has no config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return {
        "path": str(path),
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "hidden_size": config.get("hidden_size"),
        "num_hidden_layers": config.get("num_hidden_layers"),
        "num_attention_heads": config.get("num_attention_heads"),
        "num_key_value_heads": config.get("num_key_value_heads", config.get("num_attention_heads")),
        "vocab_size": config.get("vocab_size"),
        "files": sorted(p.name for p in path.iterdir() if p.is_file())[:50],
    }
