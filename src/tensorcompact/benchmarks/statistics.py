"""Benchmark harness: warmup, repeated measurement, raw samples (F-18)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from tensorcompact.core.types import Stats


@dataclass
class Measurement:
    name: str
    stats: Stats
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, **self.stats.to_json(), "metadata": self.metadata}


def measure(
    fn: Callable[[], Any],
    *,
    name: str,
    warmup: int = 3,
    iterations: int = 7,
    sync_cuda: bool = True,
) -> Measurement:
    """Warm up, then record every iteration (raw samples are retained)."""
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(iterations):
        if sync_cuda and torch.cuda.is_available():  # pragma: no cover
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        if sync_cuda and torch.cuda.is_available():  # pragma: no cover
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000.0)
    return Measurement(
        name=name,
        stats=Stats.from_samples(samples),
        metadata={"warmup": warmup, "iterations": iterations, "sync_cuda": sync_cuda},
    )


def peak_memory_bytes(reset: bool = True) -> int:
    import psutil

    if torch.cuda.is_available():  # pragma: no cover
        if reset:
            torch.cuda.reset_peak_memory_stats()
        return int(torch.cuda.max_memory_allocated())
    return int(psutil.Process().memory_info().rss)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters())
