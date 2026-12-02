"""Manifest v1.0 (SPEC §7.4).

JSON Schema is generated from this model; the model is the authority the loader
validates against.
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LAYER_NAME = re.compile(r"^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$")
# ``add_module`` refuses these because they collide with instance attributes that
# ``nn.Module.__init__`` installs (``training``, ``_modules``, ...). ``dir(class)``
# misses them; ``dir(instance)`` is the authoritative set.
RESERVED_LAYER_COMPONENTS = frozenset(dir(torch.nn.Module()))


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TensorFile(_Model):
    sha256: str = Field(min_length=64, max_length=64)
    bytes: int = Field(ge=0)

    @field_validator("sha256")
    @classmethod
    def _hex(cls, v: str) -> str:
        int(v, 16)
        return v.lower()


class LayerRecord(_Model):
    kind: Literal["mpo", "dense", "quantized"]
    tensors: list[str] = Field(min_length=1)
    in_features: int = Field(ge=1)
    out_features: int = Field(ge=1)
    has_bias: bool = False
    order: int | None = None
    method: str | None = None

    @field_validator("tensors")
    @classmethod
    def _relative_names(cls, v: list[str]) -> list[str]:
        for name in v:
            if name.startswith("/") or ".." in name.split("/"):
                raise ValueError(f"tensor name must be relative and traversal-free: {name!r}")
        return v


class PaddingRecord(_Model):
    logical_in: int = Field(ge=1)
    logical_out: int = Field(ge=1)
    padded_in: int = Field(ge=1)
    padded_out: int = Field(ge=1)
    in_factors: list[int] = Field(min_length=2)
    out_factors: list[int] = Field(min_length=2)
    strategy: str = "trailing-2d-v1"
    overhead: float = 0.0

    @field_validator("strategy")
    @classmethod
    def _known_strategy(cls, v: str) -> str:
        if v != "trailing-2d-v1":
            raise ValueError(f"unknown padding strategy {v!r}; format v1 supports 'trailing-2d-v1'")
        return v

    @model_validator(mode="after")
    def _consistent_factors(self) -> PaddingRecord:
        """Factors must be positive, same length, and multiply to the padded dims."""
        if len(self.in_factors) != len(self.out_factors):
            raise ValueError("in_factors and out_factors must have the same length")
        if any(factor < 1 for factor in (*self.in_factors, *self.out_factors)):
            raise ValueError("every padding factor must be >= 1")
        if math.prod(self.out_factors) != self.padded_out:
            raise ValueError(
                f"padded_out={self.padded_out} != prod(out_factors)={math.prod(self.out_factors)}"
            )
        if math.prod(self.in_factors) != self.padded_in:
            raise ValueError(
                f"padded_in={self.padded_in} != prod(in_factors)={math.prod(self.in_factors)}"
            )
        return self


class RankRecord(_Model):
    policy: str = "fixed"
    ranks: list[int] = Field(min_length=2)

    @field_validator("ranks")
    @classmethod
    def _boundaries(cls, v: list[int]) -> list[int]:
        if v[0] != 1 or v[-1] != 1:
            raise ValueError("boundary ranks must be 1")
        return v


class PrecisionRecord(_Model):
    storage: str = "bf16"
    accumulation: str = "fp32"
    reference_fallback: bool = False


class QuantRecord(_Model):
    """Quantization parameters of one layer (AC-134).

    Every field is cross-checked against the stored tensors on load; the two
    digests are content anchors for the scale and zero-point buffers, which are
    what make a quantized tensor reproducible.
    """

    bits: int = Field(ge=2, le=16)
    scheme: Literal["affine", "symmetric", "nf4"]
    group_size: int = Field(ge=16)
    scales_sha256: str = ""
    zero_points_sha256: str = ""
    backend: str = "torch_reference"
    reference_fallback: bool = True

    @field_validator("scales_sha256", "zero_points_sha256")
    @classmethod
    def _hex_or_empty(cls, v: str) -> str:
        if v:
            if len(v) != 64:
                raise ValueError("digest must be 64 hex characters")
            int(v, 16)
        return v.lower()


class FusionRecord(_Model):
    absorbed_from: str
    absorbed_into: str
    note: str = ""


class Provenance(_Model):
    run_id: str = ""
    created_at: str = ""
    seed: int = 0
    dataset_sha256: str | None = None
    source_model_hash: str = ""
    notes: str = ""


class Manifest(_Model):
    format: Literal["tensorcompact-mpo"] = "tensorcompact-mpo"
    format_version: Literal["1.0"] = "1.0"
    model_architecture: str
    source_model_hash: str = ""
    compression_method: str = "activation_aware_mpo"
    layers: dict[str, LayerRecord] = Field(default_factory=dict)
    tensor_shapes: dict[str, list[int]] = Field(default_factory=dict)
    padding_metadata: dict[str, PaddingRecord] = Field(default_factory=dict)
    rank_configuration: dict[str, RankRecord] = Field(default_factory=dict)
    precision_policy: dict[str, PrecisionRecord] = Field(default_factory=dict)
    quantization: dict[str, QuantRecord] | None = None
    fusion_metadata: list[FusionRecord] = Field(default_factory=list)
    software_versions: dict[str, str] = Field(default_factory=dict)
    hardware_profile: dict[str, Any] = Field(default_factory=dict)
    provenance: Provenance = Field(default_factory=Provenance)
    tensor_files: dict[str, TensorFile] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def quantized(self) -> bool:
        return bool(self.quantization)

    @model_validator(mode="after")
    def _valid_layer_names(self) -> Manifest:
        """Reject layer keys that cannot be safely walked as module paths.

        Names are split on ``.`` and passed to ``getattr``/``add_module`` by the
        CLI and the runtime. Restricting them to dotted Python identifiers (and
        forbidding dunder components) closes the fail-open path in VULN-008.
        """
        for name in (*self.layers, *(self.quantization or {})):
            if not LAYER_NAME.fullmatch(name):
                raise ValueError(f"layer name is not a dotted identifier: {name!r}")
            for part in name.split("."):
                if part.startswith("__"):
                    raise ValueError(f"layer name contains a dunder component: {name!r}")
                if part in RESERVED_LAYER_COMPONENTS:
                    raise ValueError(
                        f"layer name component {part!r} collides with nn.Module attributes"
                    )
        return self


def json_schema() -> dict[str, Any]:
    return Manifest.model_json_schema()


def total_tensor_bytes(manifest: Manifest) -> int:
    return sum(f.bytes for f in manifest.tensor_files.values())
