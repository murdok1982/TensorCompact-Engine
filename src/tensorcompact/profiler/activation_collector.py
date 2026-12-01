"""Activation collection per eligible projection (SPEC §3 F-10)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import torch

from tensorcompact.math.covariance import CovarianceAccumulator


@dataclass
class ActivationStats:
    """Per-layer activation statistics."""

    name: str
    in_features: int
    count: int = 0
    abs_mean: torch.Tensor | None = None
    abs_max: torch.Tensor | None = None
    covariance: torch.Tensor | None = None
    accumulator: CovarianceAccumulator | None = field(default=None, repr=False)

    def to_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "in_features": self.in_features,
            "count": self.count,
            "abs_mean_l2": float(self.abs_mean.norm()) if self.abs_mean is not None else None,
            "has_covariance": self.covariance is not None,
        }


class ActivationCollector:
    """Streaming collector: never stores all activations (memory-safe)."""

    def __init__(
        self, layers: dict[str, torch.nn.Module], *, dtype: torch.dtype = torch.float64
    ) -> None:
        self.layers = layers
        self.dtype = dtype
        self.stats: dict[str, ActivationStats] = {}
        self._handles: list[object] = []

    def _hook(self, name: str):  # type: ignore[no-untyped-def]
        def hook(_module: object, inputs: tuple[torch.Tensor, ...], _output: object) -> None:
            if not inputs:
                return
            x = inputs[0].detach()
            stat = self.stats[name]
            flat = x.reshape(-1, stat.in_features).to(self.dtype)
            if flat.shape[0] == 0:
                return
            absx = flat.abs()
            stat.abs_mean = (
                absx.mean(dim=0) if stat.abs_mean is None else stat.abs_mean + absx.mean(dim=0)
            )
            stat.abs_max = (
                absx.max(dim=0).values
                if stat.abs_max is None
                else torch.maximum(stat.abs_max, absx.max(dim=0).values)
            )
            if stat.accumulator is not None:
                stat.accumulator.update(flat)
            stat.count += 1

        return hook

    def start(self) -> ActivationCollector:
        for name, module in self.layers.items():
            in_features = int(getattr(module, "in_features", 0))
            if in_features <= 0:
                continue
            self.stats[name] = ActivationStats(
                name=name,
                in_features=in_features,
                accumulator=CovarianceAccumulator(in_features, dtype=self.dtype),
            )
            self._handles.append(module.register_forward_hook(self._hook(name)))
        return self

    def stop(self) -> None:
        while self._handles:
            handle = self._handles.pop()
            handle.remove()  # type: ignore[attr-defined]

    def finalize(self) -> dict[str, ActivationStats]:
        for stat in self.stats.values():
            if stat.accumulator is not None and stat.accumulator.count:
                stat.covariance = stat.accumulator.finalize()
            if stat.abs_mean is not None and stat.count:
                stat.abs_mean = stat.abs_mean / stat.count
            stat.accumulator = None
        return self.stats

    def __enter__(self) -> ActivationCollector:
        return self.start()

    def __exit__(self, *_: object) -> Literal[False]:
        self.stop()
        return False


def collect_activations(
    model: torch.nn.Module,
    batches: list[dict[str, torch.Tensor]],
    layers: Mapping[str, torch.nn.Module],
    *,
    dtype: torch.dtype = torch.float64,
) -> dict[str, ActivationStats]:
    """Run ``model`` over ``batches`` collecting per-layer statistics."""
    collector = ActivationCollector(layers, dtype=dtype)  # type: ignore[arg-type]
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), collector:
            for batch in batches:
                model(**batch)
    finally:
        model.train(was_training)
    return collector.finalize()


def pipeline(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    """Graph-friendly alias kept for extension points."""
    return {}
