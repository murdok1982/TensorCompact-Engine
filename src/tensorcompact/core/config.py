"""Strict configuration models (``extra="forbid"``).

Unknown keys are errors, not silent no-ops: a typo in a scientific parameter
must never degrade into "we ignored it and used the default".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from tensorcompact.core.errors import ConfigValidationError
from tensorcompact.core.types import Backend, Canonical, Objective, RankPolicy


class _Strict(BaseModel):
    """Base model rejecting unknown keys and validating on assignment."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, frozen=False)


class ModelSpec(_Strict):
    """Where the source model lives."""

    path: Path
    revision: str | None = None
    trust_remote_code: Literal[False] = False


class TensorizationConfig(_Strict):
    """Tensorisation search space (SPEC §6.1)."""

    orders: tuple[int, ...] = (2, 3, 4)
    alignment: int = 1
    max_padding_overhead: float = Field(default=0.05, ge=0.0, le=1.0)
    max_candidates: int = Field(default=512, ge=1, le=100_000)

    @field_validator("orders")
    @classmethod
    def _orders_valid(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if not v or any(o < 2 or o > 8 for o in v):
            raise ValueError("every order must be in [2, 8]")
        return tuple(sorted(set(v)))

    @field_validator("alignment")
    @classmethod
    def _alignment_pow2(cls, v: int) -> int:
        if v < 1 or (v & (v - 1)) != 0:
            raise ValueError("alignment must be a power of two >= 1")
        return v


class RankConfig(_Strict):
    """Rank selection policy (SPEC §6.5)."""

    policy: RankPolicy = RankPolicy.ENERGY
    max_rank: int = Field(default=64, ge=1, le=4096)
    energy: float = Field(default=0.99, gt=0.0, le=1.0)
    tolerance: float = Field(default=1e-3, gt=0.0, lt=1.0)
    budget_params: int | None = Field(default=None, gt=0)
    canonical: Canonical = Canonical.LEFT

    @field_validator("budget_params")
    @classmethod
    def _budget_requires_policy(cls, v: int | None, info: Any) -> int | None:
        policy = info.data.get("policy")
        if policy == RankPolicy.BUDGET and v is None:
            raise ValueError("policy='budget' requires budget_params")
        return v


class ActivationAwareConfig(_Strict):
    """Weighted decomposition settings (SPEC §6.8)."""

    enabled: bool = True
    regularization: float = Field(default=1e-5, gt=0.0)
    variant: Literal["retensorize", "absorb"] = "retensorize"
    max_condition_number: float = Field(default=1e8, gt=1.0)
    optimality_claim_threshold: float = Field(default=1e-3, ge=0.0)


class BudgetConfig(_Strict):
    """Hard resource limits."""

    max_vram_gb: float | None = Field(default=None, gt=0)
    max_ram_gb: float | None = Field(default=None, gt=0)
    max_latency_ms: float | None = Field(default=None, gt=0)
    safety_factor: float = Field(default=1.15, ge=1.0)


class CompressionConfig(_Strict):
    """Top-level configuration for compression runs."""

    seed: int = Field(default=0, ge=0)
    model: ModelSpec
    tensorization: TensorizationConfig = Field(default_factory=TensorizationConfig)
    rank: RankConfig = Field(default_factory=RankConfig)
    activation_aware: ActivationAwareConfig = Field(default_factory=ActivationAwareConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    dtype: Literal["float32", "float64", "bfloat16", "float16"] = "float32"
    backend: Backend = Backend.AUTO
    objective: Objective = Objective.BALANCED
    target_reduction: float = Field(default=0.60, ge=0.0, lt=1.0)
    max_perplexity_delta: float | None = Field(default=None, ge=0.0)
    offline: bool = True


class ProfileConfig(_Strict):
    """Sensitivity profiling settings."""

    ranks: tuple[int, ...] = (4, 8, 16, 32)
    seq_len: int = Field(default=128, ge=8, le=8192)
    max_samples: int = Field(default=32, ge=1)
    batch_size: int = Field(default=1, ge=1)
    delta_ppl_threshold: float = Field(default=1e-3, ge=0.0)

    @field_validator("ranks")
    @classmethod
    def _ranks_positive(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if not v or any(r < 1 for r in v):
            raise ValueError("ranks must be positive")
        return tuple(sorted(set(v)))


class HealingConfig(_Strict):
    """Knowledge-distillation / SFT settings (SPEC §6.11)."""

    mode: Literal["sft", "logit", "representation", "combined"] = "logit"
    epochs: int = Field(default=1, ge=1)
    lr: float = Field(default=2e-4, gt=0)
    batch_size: int = Field(default=1, ge=1)
    grad_accum: int = Field(default=1, ge=1)
    temperature: float = Field(default=2.0, gt=0)
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1)
    max_steps: int | None = Field(default=None, ge=1)
    early_stopping_patience: int = Field(default=2, ge=1)
    grad_checkpointing: bool = False
    amp: Literal["off", "auto", "bf16", "fp16"] = "auto"


class QuantPolicy(_Strict):
    """Hybrid precision policy (SPEC §6.10)."""

    dense_default: Literal["fp32", "fp16", "bf16", "int8", "int4", "nf4"] = "int8"
    mpo_default: Literal["fp32", "fp16", "bf16", "int8", "int4", "nf4"] = "bf16"
    sensitive_layers: tuple[str, ...] = ()
    sensitive_precision: Literal["fp32", "fp16", "bf16", "int8"] = "fp32"
    group_size: int = Field(default=128, ge=16)
    quantize_mpo_cores: bool = False
    accumulation: Literal["fp32"] = "fp32"


class GenerationConfig(_Strict):
    """Decoding settings."""

    max_new_tokens: int = Field(default=16, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    greedy: bool = True
    stop_tokens: tuple[int, ...] = ()


def load_config(path: Path, schema: type[BaseModel]) -> BaseModel:
    """Load and strictly validate a YAML/JSON config file."""
    text = path.read_text(encoding="utf-8")
    try:
        raw = yaml.safe_load(text) if path.suffix in {".yaml", ".yml"} else json.loads(text)
    except yaml.YAMLError as exc:  # pragma: no cover - message passthrough
        raise ConfigValidationError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigValidationError(f"{path} must contain a mapping at the top level")
    try:
        return schema.model_validate(raw)
    except ValidationError as exc:
        pointers = []
        for error in exc.errors():
            location = "/".join(str(part) for part in error["loc"])
            pointers.append(f"/{location}" if location else "/")
        raise ConfigValidationError(
            f"invalid configuration in {path}: pointer(s) {', '.join(pointers)}: {exc}",
            hint="Fix the named JSON pointer; unknown keys are rejected.",
            context={"path": str(path), "pointers": pointers},
        ) from exc


def dump_config(model: BaseModel) -> str:
    """Deterministic YAML serialisation (stable key order, no aliases)."""
    data = model.model_dump(mode="json")
    return yaml.safe_dump(data, sort_keys=True, default_flow_style=False)
