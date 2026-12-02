"""Runtime execution engine: load an artifact into a runnable model (SPEC §8.4).

The runtime depends only on ``math``, ``hardware`` and the *data types* of
``serialization``; it never imports the compression pipeline (AC-146).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from tensorcompact.core.errors import UnsupportedArchitectureError
from tensorcompact.runtime.artifact import RuntimeArtifact
from tensorcompact.runtime.cache_manager import CacheStats, stats_from_config
from tensorcompact.runtime.device_scheduler import DeviceScheduler
from tensorcompact.runtime.memory_manager import MemoryBudget, MemoryManager


@dataclass
class RuntimeModel:
    """A model with MPO layers materialised in place."""

    model: torch.nn.Module
    loaded: RuntimeArtifact
    placement: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def config(self) -> Any:
        return getattr(self.model, "config", None)

    def stats(self) -> dict[str, Any]:
        weights = sum(int(p.numel() * p.element_size()) for p in self.model.parameters())
        return {
            **self.loaded.stats(),
            "weight_bytes": weights,
            "placement": self.placement,
        }


def _swap_modules(base_model: torch.nn.Module, loaded: RuntimeArtifact) -> list[str]:
    """Replace every layer declared in the manifest on ``base_model``."""
    replaced: list[str] = []
    name_to_module = dict(base_model.named_modules())
    for name in loaded.layer_names():
        if name not in name_to_module:
            continue
        new_module = loaded.materialise(name)
        parent_name, _, leaf = name.rpartition(".")
        parent = base_model if not parent_name else name_to_module.get(parent_name)
        if parent is None:
            continue
        # ``add_module`` cannot shadow ``training``/``forward``/... the way
        # ``setattr`` can (VULN-008); surface a collision as a typed error.
        try:
            parent.add_module(leaf, new_module)
        except (KeyError, AttributeError) as exc:
            raise UnsupportedArchitectureError(
                f"cannot replace layer {name!r}: the name collides with a module attribute",
                context={"layer": name},
            ) from exc
        replaced.append(name)
    return replaced


def build_runtime_model(
    artifact: RuntimeArtifact | Path,
    base_model: torch.nn.Module,
    *,
    device: str = "cpu",
    budget: MemoryBudget | None = None,
    loader: Callable[[Path], RuntimeArtifact] | None = None,
    compile: bool = False,
) -> RuntimeModel:
    """Graft artifact layers onto a freshly built base model.

    A path is accepted only with an explicit ``loader`` so the runtime does not
    import the serialization package (AC-146).
    """
    if isinstance(artifact, Path):
        from tensorcompact.core.errors import ConfigValidationError

        if loader is None:
            raise ConfigValidationError(
                "build_runtime_model needs an explicit loader for a Path artifact",
                hint="Pass loader=load_compressed_model or a loaded artifact.",
            )
        loaded = loader(artifact)
    else:
        loaded = artifact
    replaced = _swap_modules(base_model, loaded)
    notes: list[str] = []
    if not replaced:
        raise UnsupportedArchitectureError(
            "no artifact layer matched the base model structure",
            hint="The base model must be built from the same config as the artifact.",
            context={"artifact_layers": len(loaded.layer_names())},
        )
    manager = MemoryManager(budget)
    manager.account_weights(base_model)
    scheduler = DeviceScheduler(policy=device)  # type: ignore[arg-type]
    placement = scheduler.apply(base_model) if device != "cpu" else dict.fromkeys(replaced, "cpu")
    if compile:
        if hasattr(torch, "compile"):
            try:
                base_model.forward = torch.compile(base_model.forward, dynamic=True)
                notes.append("compile=enabled")
            except Exception as exc:  # pragma: no cover - depends on torch build
                notes.append(f"compile=failed:{type(exc).__name__}")
        else:
            notes.append("compile=unavailable")
    base_model.eval()
    return RuntimeModel(model=base_model, loaded=loaded, placement=placement, notes=notes)


@dataclass
class ForwardTiming:
    prefill_ms: float
    decode_ms_per_token: float
    tokens: int
    peak_memory_bytes: int

    def to_json(self) -> dict[str, Any]:
        return {
            "prefill_ms": self.prefill_ms,
            "decode_ms_per_token": self.decode_ms_per_token,
            "tokens": self.tokens,
            "peak_memory_bytes": self.peak_memory_bytes,
        }


@torch.no_grad()
def measure_forward(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    decode_steps: int = 4,
    warmup: int = 1,
) -> ForwardTiming:
    """Separate prefill (full prompt) from decode (one token at a time)."""
    for _ in range(warmup):
        model(input_ids=input_ids)
    start = time.perf_counter()
    out = model(input_ids=input_ids)
    prefill_ms = (time.perf_counter() - start) * 1000.0

    next_token = out.logits[:, -1:, :].argmax(dim=-1)
    sequence = input_ids
    decode_start = time.perf_counter()
    for _ in range(decode_steps):
        sequence = torch.cat([sequence, next_token], dim=1)
        out = model(input_ids=sequence)
        next_token = out.logits[:, -1:, :].argmax(dim=-1)
    decode_ms = (time.perf_counter() - decode_start) * 1000.0 / max(decode_steps, 1)

    return ForwardTiming(
        prefill_ms=prefill_ms,
        decode_ms_per_token=decode_ms,
        tokens=int(input_ids.shape[1]) + decode_steps,
        peak_memory_bytes=MemoryManager().peak_bytes(),
    )


def kv_stats(
    model: torch.nn.Module, *, seq_len: int, batch: int, element_bytes: int = 2
) -> CacheStats:
    config = getattr(model, "config", None)
    if config is None:
        raise UnsupportedArchitectureError("model exposes no config; cannot size the KV cache")
    return stats_from_config(config, seq_len=seq_len, batch=batch, element_bytes=element_bytes)
