"""Sensitivity report schema and persistence (SPEC §7.5, AC-083)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tensorcompact.core.io import atomic_write_json, read_json_strict
from tensorcompact.core.provenance import environment_fingerprint, sha256_json, short_hash


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Probe(_Model):
    rank: int = Field(ge=1)
    relative_error: float
    delta_ppl: float | None = None
    kl: float | None = None
    weighted_error: float | None = None
    reason: str | None = None  # set to "not_probed" instead of inventing values


class Curve(_Model):
    layer: str
    projection: str
    source_shape: tuple[int, int]
    probes: list[Probe] = Field(default_factory=list)


class SensitivityReport(_Model):
    schema_version: str = "1.0"
    model: dict[str, Any]
    dataset: dict[str, Any]
    seed: int
    baseline: dict[str, Any]
    curves: list[Curve] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)
    software: dict[str, Any] = Field(default_factory=dict)
    hardware: dict[str, Any] = Field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def curve_for(self, layer: str) -> Curve | None:
        return next((c for c in self.curves if c.layer == layer), None)

    def best_rank(self, layer: str, *, max_delta_ppl: float) -> int | None:
        """Largest probed rank whose delta is within budget (None if none fits)."""
        curve = self.curve_for(layer)
        if not curve:
            return None
        fitting = [
            p.rank for p in curve.probes if p.delta_ppl is not None and p.delta_ppl <= max_delta_ppl
        ]
        return max(fitting) if fitting else None


def save_report(report: SensitivityReport, path: Path) -> str:
    payload = report.to_json()
    atomic_write_json(path, payload)
    return sha256_json(payload)


def load_report(path: Path) -> SensitivityReport:
    data = read_json_strict(path)
    return SensitivityReport.model_validate(data)


def report_id(report: SensitivityReport) -> str:
    return short_hash(
        {
            "curves": [(c.layer, [(p.rank, p.delta_ppl) for p in c.probes]) for c in report.curves],
            "seed": report.seed,
            "dataset": report.dataset,
        }
    )


def write_checkpoint(path: Path, completed: dict[str, Any], signature: str | None = None) -> None:
    atomic_write_json(path, {"version": 2, "signature": signature, "completed": completed})


def read_checkpoint_header(path: Path) -> tuple[str | None, dict[str, Any]]:
    """Return ``(signature, completed)``; tolerates the legacy v1 format."""
    if not path.is_file():
        return None, {}
    try:
        data = read_json_strict(path)
    except (ValueError, json.JSONDecodeError):
        return None, {}
    if not isinstance(data, dict):
        return None, {}
    return data.get("signature"), data.get("completed", {})


def read_checkpoint(path: Path) -> dict[str, Any]:
    return read_checkpoint_header(path)[1]


def make_report(
    *,
    model: dict[str, Any],
    dataset: dict[str, Any],
    seed: int,
    baseline: dict[str, Any],
    curves: list[Curve],
    config: dict[str, Any],
    hardware: dict[str, Any] | None = None,
) -> SensitivityReport:
    return SensitivityReport(
        model=model,
        dataset=dataset,
        seed=seed,
        baseline=baseline,
        curves=curves,
        config=config,
        software=environment_fingerprint(),
        hardware=hardware or {},
    )
