"""Metric containers: four independent quantities, never merged (AC-163)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SizeMetrics:
    params: int
    bytes_on_disk: int
    layers: int = 0

    def to_json(self) -> dict[str, Any]:
        return {"params": self.params, "bytes_on_disk": self.bytes_on_disk, "layers": self.layers}


@dataclass
class QualityMetrics:
    perplexity: float | None = None
    delta_ppl: float | None = None
    kl: float | None = None
    tokens: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "perplexity": self.perplexity,
            "delta_ppl": self.delta_ppl,
            "kl": self.kl,
            "tokens": self.tokens,
        }


@dataclass
class MemoryMetrics:
    weights_bytes: int = 0
    kv_cache_bytes: int = 0
    peak_ram_bytes: int = 0
    peak_vram_bytes: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "weights_bytes": self.weights_bytes,
            "kv_cache_bytes": self.kv_cache_bytes,
            "peak_ram_bytes": self.peak_ram_bytes,
            "peak_vram_bytes": self.peak_vram_bytes,
        }


@dataclass
class LatencyMetrics:
    prefill_ms: float | None = None
    decode_ms_per_token: float | None = None
    throughput_tokens_s: float | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "prefill_ms": self.prefill_ms,
            "decode_ms_per_token": self.decode_ms_per_token,
            "throughput_tokens_s": self.throughput_tokens_s,
        }


@dataclass
class BenchmarkReport:
    run_id: str
    original: SizeMetrics
    compressed: SizeMetrics
    quality: QualityMetrics = field(default_factory=QualityMetrics)
    memory: MemoryMetrics = field(default_factory=MemoryMetrics)
    latency: dict[str, LatencyMetrics] = field(default_factory=dict)
    hardware_fingerprint: str = ""
    environment: dict[str, Any] = field(default_factory=dict)
    raw_samples: dict[str, list[float]] = field(default_factory=dict)
    status: str = "ok"
    mpo_slower_than_dense: bool | None = None
    limitations: list[str] = field(default_factory=list)

    @property
    def parameter_reduction(self) -> float:
        if not self.original.params:
            return 0.0
        return 1.0 - self.compressed.params / self.original.params

    @property
    def serialized_reduction(self) -> float:
        if not self.original.bytes_on_disk:
            return 0.0
        return 1.0 - self.compressed.bytes_on_disk / self.original.bytes_on_disk

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "run_id": self.run_id,
            "status": self.status,
            "parameter_reduction": self.parameter_reduction,
            "serialized_size_reduction": self.serialized_reduction,
            "original": self.original.to_json(),
            "compressed": self.compressed.to_json(),
            "quality": self.quality.to_json(),
            "memory": self.memory.to_json(),
            "latency": {k: v.to_json() for k, v in self.latency.items()},
            "hardware_fingerprint": self.hardware_fingerprint,
            "environment": self.environment,
            "raw_samples": self.raw_samples,
            "mpo_slower_than_dense": self.mpo_slower_than_dense,
            "limitations": self.limitations,
        }
