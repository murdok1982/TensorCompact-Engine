"""Shared enums, dataclasses and protocols used across subsystems."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Protocol

import torch


class RankPolicy(StrEnum):
    """How bond ranks are chosen during TT-SVD (SPEC §6.5)."""

    FIXED = "fixed"
    ENERGY = "energy"
    TOLERANCE = "tolerance"
    BUDGET = "budget"


class Canonical(StrEnum):
    """Singular-value absorption policy (SPEC §6.6)."""

    LEFT = "left"
    RIGHT = "right"
    BALANCED = "balanced"


class Backend(StrEnum):
    """Contraction backend identifiers."""

    AUTO = "auto"
    EAGER = "eager"
    COMPILE = "compile"
    TRITON = "triton"
    CUDA = "cuda"


class Objective(StrEnum):
    """Optimisation profile for plan generation."""

    QUALITY = "quality"
    COMPRESSION = "compression"
    SPEED = "speed"
    MEMORY = "memory"
    BALANCED = "balanced"


class Action(StrEnum):
    """Per-layer decision."""

    COMPRESS = "compress"
    SKIP = "skip"


@dataclass(frozen=True)
class Capability:
    """Result of an actual capability probe (never an assumption)."""

    name: str
    available: bool
    reason: str | None = None
    version: str | None = None

    def require(self) -> None:
        """Raise if the capability is unavailable."""
        from tensorcompact.core.errors import BackendUnavailableError

        if not self.available:
            raise BackendUnavailableError(
                f"backend '{self.name}' is unavailable: {self.reason}",
                context={"backend": self.name, "reason": self.reason},
            )


@dataclass(frozen=True)
class PaddingRecord:
    """Padding metadata for one layer (SPEC §6.7)."""

    logical_in: int
    logical_out: int
    padded_in: int
    padded_out: int
    in_factors: tuple[int, ...]
    out_factors: tuple[int, ...]
    strategy: str = "trailing-2d-v1"

    @property
    def overhead(self) -> float:
        """Relative inflation of the element count caused by padding."""
        base = self.logical_in * self.logical_out
        if base == 0:
            return 0.0
        return (self.padded_in * self.padded_out) / base - 1.0

    @property
    def exact(self) -> bool:
        return self.padded_in == self.logical_in and self.padded_out == self.logical_out

    def to_json(self) -> dict[str, Any]:
        return {
            "logical_in": self.logical_in,
            "logical_out": self.logical_out,
            "padded_in": self.padded_in,
            "padded_out": self.padded_out,
            "in_factors": list(self.in_factors),
            "out_factors": list(self.out_factors),
            "strategy": self.strategy,
            "overhead": self.overhead,
        }


@dataclass
class DecompositionResult:
    """Common output of every decomposer (SPEC §3 F-06)."""

    method: str
    logical_shape: tuple[int, int]
    representation: str
    ranks: tuple[int, ...]
    relative_error: float
    weighted_relative_error: float | None
    weighted_error_regret: float | None
    params: int
    elapsed_s: float
    peak_bytes: int
    precision: str
    cores: list[torch.Tensor] = field(default_factory=list)
    per_step_error: list[float] = field(default_factory=list)
    per_step_energy: list[float] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "logical_shape": list(self.logical_shape),
            "representation": self.representation,
            "ranks": list(self.ranks),
            "relative_error": self.relative_error,
            "weighted_relative_error": self.weighted_relative_error,
            "weighted_error_regret": self.weighted_error_regret,
            "params": self.params,
            "elapsed_s": self.elapsed_s,
            "peak_bytes": self.peak_bytes,
            "precision": self.precision,
            "per_step_error": list(self.per_step_error),
            "per_step_energy": list(self.per_step_energy),
            "details": dict(self.details),
        }


class Decomposer(Protocol):
    """Protocol every registered decomposition method implements."""

    name: str

    def fit(self, weight: torch.Tensor, **kwargs: Any) -> DecompositionResult: ...


@dataclass(frozen=True)
class Stats:
    """Summary statistics for latency samples (SPEC §6.12)."""

    n: int
    median: float
    p90: float
    std: float
    min: float
    max: float
    samples: tuple[float, ...]

    @classmethod
    def from_samples(cls, samples: Sequence[float]) -> Stats:
        import statistics

        vals = sorted(float(s) for s in samples)
        if not vals:
            raise ValueError("no samples")
        n = len(vals)
        p90 = vals[min(n - 1, round(0.9 * (n - 1)))]
        return cls(
            n=n,
            median=statistics.median(vals),
            p90=p90,
            std=statistics.pstdev(vals) if n > 1 else 0.0,
            min=vals[0],
            max=vals[-1],
            samples=tuple(vals),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "median": self.median,
            "p90": self.p90,
            "std": self.std,
            "min": self.min,
            "max": self.max,
            "samples": list(self.samples),
        }


Precision = Literal["float32", "float64", "bfloat16", "float16"]
