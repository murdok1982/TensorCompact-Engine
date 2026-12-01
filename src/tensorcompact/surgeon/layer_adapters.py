"""Concrete layer adapters and projection discovery (PATTERN fallback lives here)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from tensorcompact.surgeon.architecture_registry import (
    PROJECTIONS,
    ArchitectureAdapter,
    attention_layout,
    resolve_adapter,
)


@dataclass(frozen=True)
class ProjectionRef:
    """A resolved eligible projection."""

    layer_name: str
    projection: str
    block_index: int
    module: torch.nn.Linear

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.module.out_features), int(self.module.in_features))

    @property
    def params(self) -> int:
        return int(self.module.weight.numel())


def discover_projections(
    model: torch.nn.Module, config: Any
) -> tuple[ArchitectureAdapter, list[ProjectionRef]]:
    """Return the adapter and every eligible projection with its stable name."""
    adapter = resolve_adapter(config)
    name_by_id = {id(module): name for name, module in model.named_modules()}
    refs: list[ProjectionRef] = []
    for block_index, block in enumerate(adapter.blocks(model)):
        block_name = name_by_id.get(id(block), str(block_index))
        for local_name, module in adapter.projections(block).items():
            projection = local_name.rsplit(".", 1)[-1]
            if projection not in PROJECTIONS:
                continue
            full_name = f"{block_name}.{local_name}" if block_name else local_name
            refs.append(
                ProjectionRef(
                    layer_name=full_name,
                    projection=projection,
                    block_index=block_index,
                    module=module,
                )
            )
    return adapter, refs


def as_mapping(refs: list[ProjectionRef]) -> dict[str, torch.nn.Module]:
    return {ref.layer_name: ref.module for ref in refs}


def eligible_names(model: torch.nn.Module, config: Any) -> set[str]:
    _adapter, refs = discover_projections(model, config)
    return {ref.layer_name for ref in refs}


def excluded_modules() -> tuple[str, ...]:
    """Never compressed by default (SPEC §3 F-12)."""
    return ("embed_tokens", "lm_head", "embed_in", "embed_out", "norm", "layernorm")


def summary(config: Any) -> dict[str, Any]:
    return {
        "model_type": getattr(config, "model_type", None),
        "hidden_size": getattr(config, "hidden_size", None),
        "num_hidden_layers": getattr(config, "num_hidden_layers", None),
        "vocab_size": getattr(config, "vocab_size", None),
        "attention": attention_layout(config),
    }
