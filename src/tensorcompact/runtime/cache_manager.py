"""KV-cache accounting, kept strictly separate from weight memory (AC-142)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tensorcompact.hardware.memory_estimator import kv_cache_bytes


@dataclass
class CacheStats:
    layers: int
    kv_heads: int
    head_dim: int
    seq_len: int
    batch: int
    element_bytes: int

    @property
    def bytes(self) -> int:
        return kv_cache_bytes(
            layers=self.layers,
            kv_heads=self.kv_heads,
            head_dim=self.head_dim,
            seq_len=self.seq_len,
            batch=self.batch,
            element_bytes=self.element_bytes,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "layers": self.layers,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "seq_len": self.seq_len,
            "batch": self.batch,
            "element_bytes": self.element_bytes,
            "bytes": self.bytes,
        }


class CacheManager:
    """Tracks the analytic KV size plus the measured delta when available."""

    def __init__(self, stats: CacheStats) -> None:
        self.stats = stats
        self.measured_bytes: int | None = None

    def measure(self, before: int, after: int) -> int:
        self.measured_bytes = max(0, after - before)
        return self.measured_bytes

    @property
    def estimate_error(self) -> float | None:
        if self.measured_bytes is None or self.stats.bytes == 0:
            return None
        return (self.measured_bytes - self.stats.bytes) / self.stats.bytes

    def to_json(self) -> dict[str, Any]:
        return {
            **self.stats.to_json(),
            "measured_bytes": self.measured_bytes,
            "estimate_error": self.estimate_error,
        }


def stats_from_config(
    config: Any, *, seq_len: int, batch: int, element_bytes: int = 2
) -> CacheStats:
    heads = int(getattr(config, "num_attention_heads", 1) or 1)
    kv_heads = int(getattr(config, "num_key_value_heads", heads) or heads)
    hidden = int(getattr(config, "hidden_size", 0) or 0)
    head_dim = int(getattr(config, "head_dim", 0) or (hidden // heads if heads else 0))
    return CacheStats(
        layers=int(getattr(config, "num_hidden_layers", 0) or 0),
        kv_heads=kv_heads,
        head_dim=head_dim,
        seq_len=seq_len,
        batch=batch,
        element_bytes=element_bytes,
    )
