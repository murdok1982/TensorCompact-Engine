"""Runtime memory accounting and budget enforcement (AC-144)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from tensorcompact.core.errors import MemoryBudgetExceededError


@dataclass
class MemoryBudget:
    """Hard limits for one inference process."""

    total_bytes: int | None = None
    weights_bytes: int = 0
    kv_cache_bytes: int = 0
    activation_bytes: int = 0
    reserved_bytes: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def committed(self) -> int:
        return (
            self.weights_bytes + self.kv_cache_bytes + self.activation_bytes + self.reserved_bytes
        )

    @property
    def remaining(self) -> int | None:
        if self.total_bytes is None:
            return None
        return self.total_bytes - self.committed

    def reserve(self, n_bytes: int, *, what: str) -> None:
        """Reserve before allocating, so the failure is deterministic."""
        if self.total_bytes is not None and self.committed + n_bytes > self.total_bytes:
            raise MemoryBudgetExceededError(
                f"cannot reserve {n_bytes} bytes for {what}: budget exceeded",
                hint="Lower batch size or sequence length, or raise --max-memory.",
                context={
                    "required_bytes": self.committed + n_bytes,
                    "budget_bytes": self.total_bytes,
                    "what": what,
                },
            )
        self.reserved_bytes += n_bytes
        self.history.append({"what": what, "bytes": n_bytes})

    def release(self, n_bytes: int) -> None:
        self.reserved_bytes = max(0, self.reserved_bytes - n_bytes)

    def to_json(self) -> dict[str, Any]:
        return {
            "total_bytes": self.total_bytes,
            "committed_bytes": self.committed,
            "remaining_bytes": self.remaining,
            "weights_bytes": self.weights_bytes,
            "kv_cache_bytes": self.kv_cache_bytes,
            "activation_bytes": self.activation_bytes,
            "reservations": self.history[-20:],
        }


class MemoryManager:
    """Tracks allocations and enforces the budget before they happen."""

    def __init__(self, budget: MemoryBudget | None = None) -> None:
        self.budget = budget or MemoryBudget()

    def account_weights(self, model: torch.nn.Module) -> int:
        total = sum(int(p.numel() * p.element_size()) for p in model.parameters())
        self.budget.weights_bytes = total
        return total

    def account_kv_cache(self, n_bytes: int) -> None:
        self.budget.kv_cache_bytes = n_bytes

    def check(self, additional_bytes: int, *, what: str = "tensor") -> None:
        self.budget.reserve(additional_bytes, what=what)
        self.budget.release(additional_bytes)
        self.budget.activation_bytes = max(self.budget.activation_bytes, additional_bytes)

    def reset_peak(self) -> None:
        if torch.cuda.is_available():  # pragma: no cover
            torch.cuda.reset_peak_memory_stats()

    def peak_bytes(self) -> int:
        if torch.cuda.is_available():  # pragma: no cover
            return int(torch.cuda.max_memory_allocated())
        import psutil

        return int(psutil.Process().memory_info().rss)

    def to_json(self) -> dict[str, Any]:
        return self.budget.to_json()
