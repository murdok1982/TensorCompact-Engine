"""``compression_plan.yaml`` schema and deterministic serialisation (SPEC §7.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from tensorcompact.core.io import atomic_write_text
from tensorcompact.core.provenance import environment_fingerprint, sha256_json, short_hash


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RankPlan(_Model):
    policy: Literal["fixed", "energy", "tolerance", "budget"] = "fixed"
    internal_ranks: list[int] = Field(default_factory=list)
    max_rank: int = Field(ge=1)

    @field_validator("internal_ranks")
    @classmethod
    def _ranks_positive(cls, v: list[int]) -> list[int]:
        if any(r < 1 for r in v):
            raise ValueError("ranks must be >= 1 (boundary ranks are implicit)")
        return v


class PrecisionPlan(_Model):
    storage: Literal["fp32", "fp16", "bf16", "int8", "int4", "nf4"] = "bf16"
    accumulation: Literal["fp32"] = "fp32"


class LayerEstimates(_Model):
    params: int = Field(ge=0)
    weighted_error: float | None = None
    relative_error: float | None = None
    peak_temp_bytes: int = Field(ge=0)
    latency_ms: float | None = None


class LayerPlan(_Model):
    name: str
    action: Literal["compress", "skip"]
    reason: str | None = None
    method: str | None = None
    order: int | None = None
    out_factors: list[int] = Field(default_factory=list)
    in_factors: list[int] = Field(default_factory=list)
    rank: RankPlan | None = None
    precision: PrecisionPlan = Field(default_factory=PrecisionPlan)
    estimates: LayerEstimates

    @field_validator("reason")
    @classmethod
    def _skip_needs_reason(cls, v: str | None, info: Any) -> str | None:
        if info.data.get("action") == "skip" and not v:
            raise ValueError("a skipped layer must carry a machine-readable reason")
        return v


class PlanSummary(_Model):
    parameter_reduction: float
    serialized_size_reduction: float
    peak_memory_reduction: float = 0.0
    skipped_layers: list[str] = Field(default_factory=list)
    binding_constraint: str | None = None
    total_params_before: int = 0
    total_params_after: int = 0


class Provenance(_Model):
    sensitivity_report_sha256: str = ""
    algorithm: str = "greedy-marginal-error-v1"
    candidate_count: int = 0
    seed: int = 0
    software: dict[str, Any] = Field(default_factory=dict)
    hardware_fingerprint: str = ""
    objective_profile: dict[str, Any] = Field(default_factory=dict)


class Target(_Model):
    parameter_reduction: float = Field(ge=0.0, lt=1.0)
    max_perplexity_delta: float | None = None
    max_vram_gb: float | None = None
    max_ram_gb: float | None = None
    objective: Literal["quality", "compression", "speed", "memory", "balanced"] = "balanced"


class CompressionPlan(_Model):
    format: Literal["tensorcompact-plan"] = "tensorcompact-plan"
    format_version: Literal["1.0"] = "1.0"
    plan_id: str = ""
    created_with: dict[str, str] = Field(default_factory=dict)
    seed: int = 0
    target: Target
    backend: dict[str, Any] = Field(
        default_factory=lambda: {"preferred": "eager", "allow_substitution": False}
    )
    layers: list[LayerPlan] = Field(default_factory=list)
    summary: PlanSummary
    provenance: Provenance = Field(default_factory=Provenance)

    def finalise(self) -> CompressionPlan:
        """Compute the deterministic ``plan_id`` and creation metadata."""
        payload = self.model_dump(mode="json", exclude={"plan_id", "created_with"})
        self.plan_id = short_hash(payload)
        env = environment_fingerprint()
        self.created_with = {
            "tensorcompact": str(env["tensorcompact"]),
            "torch": str(env["torch"]),
        }
        return self

    def layer(self, name: str) -> LayerPlan | None:
        return next((layer for layer in self.layers if layer.name == name), None)

    def compressed_layers(self) -> list[LayerPlan]:
        return [layer for layer in self.layers if layer.action == "compress"]


def dump_plan(plan: CompressionPlan, path: Path) -> str:
    """Write YAML with a stable, human-readable key order."""
    payload = plan.model_dump(mode="json")
    text = yaml.safe_dump(payload, sort_keys=False, default_flow_style=False, allow_unicode=True)
    atomic_write_text(path, text)
    return sha256_json(payload)


def load_plan(path: Path) -> CompressionPlan:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return CompressionPlan.model_validate(raw)


def plan_sha256(plan: CompressionPlan) -> str:
    return sha256_json(plan.model_dump(mode="json"))
