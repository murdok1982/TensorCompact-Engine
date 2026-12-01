"""One-block-at-a-time processing under an explicit memory budget (ADR-008)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, TypeVar

import torch

from tensorcompact.core.errors import MemoryBudgetExceededError

T = TypeVar("T")
R = TypeVar("R")


@dataclass
class BlockScheduler:
    """Iterate decoder blocks, enforcing a per-step budget."""

    blocks: list[torch.nn.Module]
    budget_bytes: int | None = None

    def __len__(self) -> int:
        return len(self.blocks)

    def block_bytes(self, block: torch.nn.Module) -> int:
        return sum(int(p.numel() * p.element_size()) for p in block.parameters())

    def check(self, block: torch.nn.Module) -> None:
        if self.budget_bytes is None:
            return
        required = self.block_bytes(block)
        if required > self.budget_bytes:
            raise MemoryBudgetExceededError(
                "block exceeds the configured memory budget",
                hint=(
                    "Lower --block-budget cannot help here; use a smaller model or split the block."
                ),
                context={"required_bytes": required, "budget_bytes": self.budget_bytes},
            )

    def run(self, fn: Callable[[torch.nn.Module], R]) -> Iterator[tuple[int, R]]:
        """Process each block exactly once, freeing references eagerly."""
        for index, block in enumerate(self.blocks):
            self.check(block)
            yield index, fn(block)
            del block


def stream_layers(
    model: torch.nn.Module,
    *,
    budget_bytes: int | None = None,
    fn: Callable[[str, torch.nn.Linear], T] | None = None,
) -> Iterator[tuple[str, T | None]]:
    """Yield eligible linear layers one at a time, respecting the budget."""
    used = 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            size = int(module.weight.numel() * module.weight.element_size())
            if budget_bytes is not None and used + size > budget_bytes:
                raise MemoryBudgetExceededError(
                    "streaming budget exceeded while visiting layers",
                    context={"used_bytes": used, "next_bytes": size, "budget_bytes": budget_bytes},
                )
            used += size
            yield name, fn(name, module) if fn else None
            used -= size


def estimate_block_overhead(block: torch.nn.Module, factor: float = 2.105) -> int:
    """Bytes required to decompose a block (padded + interleaved + workspace)."""
    weights = sum(int(p.numel() * p.element_size()) for p in block.parameters())
    return int(weights * factor)


class BlockOffloader:
    """Moves blocks between devices while never holding two on the GPU."""

    def __init__(self, blocks: list[torch.nn.Module], *, device: str = "cpu") -> None:
        self.blocks = blocks
        self.device = device

    def __iter__(self) -> Iterator[tuple[int, torch.nn.Module]]:
        for index, block in enumerate(self.blocks):
            previous = next(block.parameters()).device
            block.to(self.device)
            yield index, block
            if self.device != "cpu":
                block.to("cpu")
            else:
                block.to(previous)

    def peak_device_blocks(self) -> int:
        return 1


def summarise(blocks: list[torch.nn.Module]) -> dict[str, Any]:
    return {
        "blocks": len(blocks),
        "total_bytes": sum(
            int(p.numel() * p.element_size()) for b in blocks for p in b.parameters()
        ),
        "largest_block_bytes": max(
            (sum(int(p.numel() * p.element_size()) for p in b.parameters()) for b in blocks),
            default=0,
        ),
    }
