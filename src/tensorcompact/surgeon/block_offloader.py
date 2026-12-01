"""Block offloading re-export (kept as its own module per the architecture tree)."""

from __future__ import annotations

from tensorcompact.surgeon.streaming import BlockOffloader, BlockScheduler

__all__ = ["BlockOffloader", "BlockScheduler"]
