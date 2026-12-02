"""Hardware profile schema (ARCHITECTURE §3)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CpuInfo(_Model):
    model: str | None = None
    reason: str | None = None
    physical_cores: int = Field(ge=1)
    logical_cores: int = Field(ge=1)
    architecture: str | None = None


class GpuInfo(_Model):
    index: int
    name: str
    total_memory_bytes: int = Field(ge=0)
    capability: tuple[int, int] | None = None
    driver: str | None = None


class GpuSummary(_Model):
    devices: list[GpuInfo] = Field(default_factory=list)
    reason: str | None = None
    cuda_version: str | None = None
    cudnn_version: int | None = None


class MemoryInfo(_Model):
    total_bytes: int = Field(ge=0)
    # Runtime measurement, not part of the stable machine identity (AC-011).
    available_bytes: int = Field(default=0, ge=0, exclude=True)


class DiskInfo(_Model):
    workdir: str
    # Runtime measurement, excluded from the stable serialisation (AC-011).
    free_bytes: int = Field(default=0, ge=0, exclude=True)
    total_bytes: int = Field(ge=0)


class CapabilityInfo(_Model):
    available: bool
    reason: str | None = None
    version: str | None = None


class HardwareProfile(_Model):
    schema_version: str = "1.0"
    generated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    cpu: CpuInfo
    memory: MemoryInfo
    disk: DiskInfo
    gpu: GpuSummary
    capabilities: dict[str, CapabilityInfo] = Field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def fingerprint(self) -> str:
        """Stable identity of the machine, independent of volatile fields."""
        from tensorcompact.core.provenance import sha256_json

        return sha256_json(
            {
                "cpu": self.cpu.model_dump(),
                "memory_total": self.memory.total_bytes,
                "gpu": [g.model_dump() for g in self.gpu.devices],
                "arch": self.cpu.architecture,
            }
        )

    @property
    def has_cuda(self) -> bool:
        return bool(self.gpu.devices)
