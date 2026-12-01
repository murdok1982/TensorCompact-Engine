"""Prefill / decode graph orchestration (AC-141)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from tensorcompact.core.types import Stats


@dataclass
class GraphTiming:
    prefill: Stats
    decode: Stats
    batch: int
    prompt_length: int

    def to_json(self) -> dict[str, Any]:
        return {
            "prefill_ms": self.prefill.to_json(),
            "decode_ms_per_token": self.decode.to_json(),
            "batch": self.batch,
            "prompt_length": self.prompt_length,
        }


@torch.no_grad()
def time_prefill(
    model: torch.nn.Module, input_ids: torch.Tensor, *, iterations: int = 5, warmup: int = 1
) -> Stats:
    for _ in range(warmup):
        model(input_ids=input_ids)
    samples: list[float] = []
    for _ in range(iterations):
        if torch.cuda.is_available():  # pragma: no cover
            torch.cuda.synchronize()
        import time

        start = time.perf_counter()
        model(input_ids=input_ids)
        if torch.cuda.is_available():  # pragma: no cover
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000.0)
    return Stats.from_samples(samples)


@torch.no_grad()
def time_decode(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    steps: int = 4,
    iterations: int = 3,
    warmup: int = 1,
) -> Stats:
    for _ in range(warmup):
        model(input_ids=input_ids)
    samples: list[float] = []
    for _ in range(iterations):
        sequence = input_ids
        import time

        start = time.perf_counter()
        for _ in range(steps):
            out = model(input_ids=sequence)
            token = out.logits[:, -1:, :].argmax(dim=-1)
            sequence = torch.cat([sequence, token], dim=1)
        samples.append((time.perf_counter() - start) * 1000.0 / steps)
    return Stats.from_samples(samples)


def summarise(timing: GraphTiming) -> str:
    return (
        f"prefill {timing.prefill.median:.2f} ms (p90 {timing.prefill.p90:.2f}), "
        f"decode {timing.decode.median:.2f} ms/token (p90 {timing.decode.p90:.2f})"
    )


@dataclass
class ExecutionTrace:
    events: list[dict[str, Any]] = field(default_factory=list)

    def record(self, name: str, **fields: Any) -> None:
        self.events.append({"event": name, **fields})

    def to_json(self) -> dict[str, Any]:
        return {"events": self.events}
