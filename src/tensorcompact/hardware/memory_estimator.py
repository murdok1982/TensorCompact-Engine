"""Analytic memory and disk estimation (SPEC §3 F-03)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from tensorcompact.core.errors import InsufficientResourcesError
from tensorcompact.hardware.hardware_profile import HardwareProfile

DTYPE_BYTES = {"float32": 4, "float64": 8, "bfloat16": 2, "float16": 2, "int8": 1, "int4": 0.5}


@dataclass
class ResourceEstimate:
    """Line-item estimate. Every number has a formula and a confidence label."""

    source_weights_bytes: int
    padded_copy_bytes: int
    interleaved_copy_bytes: int
    svd_workspace_bytes: int
    cores_bytes: int
    dense_layer_bytes: int
    optimizer_bytes: int
    gradient_bytes: int
    activation_bytes: int
    kv_cache_bytes: int
    teacher_student_bytes: int
    disk_artifact_bytes: int
    formulas: dict[str, str] = field(default_factory=dict)
    confidence: str = "analytic"

    @property
    def peak_bytes(self) -> int:
        """Worst-case simultaneous residency during streaming compression."""
        return (
            self.source_weights_bytes
            + max(self.padded_copy_bytes + self.interleaved_copy_bytes, 0)
            + self.svd_workspace_bytes
            + self.cores_bytes
            + self.activation_bytes
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "source_weights_bytes": self.source_weights_bytes,
            "padded_copy_bytes": self.padded_copy_bytes,
            "interleaved_copy_bytes": self.interleaved_copy_bytes,
            "svd_workspace_bytes": self.svd_workspace_bytes,
            "cores_bytes": self.cores_bytes,
            "dense_layer_bytes": self.dense_layer_bytes,
            "optimizer_bytes": self.optimizer_bytes,
            "gradient_bytes": self.gradient_bytes,
            "activation_bytes": self.activation_bytes,
            "kv_cache_bytes": self.kv_cache_bytes,
            "teacher_student_bytes": self.teacher_student_bytes,
            "disk_artifact_bytes": self.disk_artifact_bytes,
            "peak_bytes": self.peak_bytes,
            "formulas": self.formulas,
            "confidence": self.confidence,
        }


def kv_cache_bytes(
    *, layers: int, kv_heads: int, head_dim: int, seq_len: int, batch: int, element_bytes: int = 2
) -> int:
    """``2 * L * H_kv * D * S * B * bytes`` — K and V, per SPEC §6.12."""
    return int(2 * layers * kv_heads * head_dim * seq_len * batch * element_bytes)


def estimate_resources(
    *,
    total_params: int,
    eligible_params: int,
    largest_layer_params: int,
    dtype: str = "float32",
    max_rank: int = 64,
    block_tokens: int = 1,
    svd_workspace_factor: float = 2.5,
    trainable: bool = False,
    teacher_params: int = 0,
    kv: dict[str, int] | None = None,
) -> ResourceEstimate:
    """Estimate the cost of compressing a model under streaming (ADR-008)."""
    b = DTYPE_BYTES.get(dtype, 4)
    source = int(total_params * b)
    # Only the largest layer is resident padded + interleaved at once.
    padded = int(largest_layer_params * b * 1.05)
    interleaved = int(largest_layer_params * b * 1.05)
    svd_workspace = int(largest_layer_params * b * svd_workspace_factor)
    # Core storage: bounded by the eligible parameter count scaled by rank ratio.
    cores = int(eligible_params * b * 0.5)
    dense_layer = int(largest_layer_params * b)
    optimizer = int(eligible_params * 8) if trainable else 0  # AdamW m, v in fp32
    gradients = int(eligible_params * b) if trainable else 0
    activations = int(block_tokens * largest_layer_params**0.5 * b * 8)
    kv_bytes = kv_cache_bytes(**kv) if kv else 0
    teacher = int(teacher_params * b) if teacher_params else 0
    disk = int(eligible_params * b * 0.6 + total_params * 0.02)

    return ResourceEstimate(
        source_weights_bytes=source,
        padded_copy_bytes=padded,
        interleaved_copy_bytes=interleaved,
        svd_workspace_bytes=svd_workspace,
        cores_bytes=cores,
        dense_layer_bytes=dense_layer,
        optimizer_bytes=optimizer,
        gradient_bytes=gradients,
        activation_bytes=activations,
        kv_cache_bytes=kv_bytes,
        teacher_student_bytes=teacher,
        disk_artifact_bytes=disk,
        formulas={
            "source_weights": "total_params * dtype_bytes",
            "padded_copy": "largest_layer_params * dtype_bytes * 1.05",
            "interleaved_copy": "largest_layer_params * dtype_bytes * 1.05",
            "svd_workspace": "largest_layer_params * dtype_bytes * factor",
            "cores": "eligible_params * dtype_bytes * 0.5",
            "optimizer": "eligible_params * 8 (AdamW fp32 states)",
            "kv_cache": "2 * layers * kv_heads * head_dim * seq * batch * bytes",
            "peak": "source + padded + interleaved + svd_workspace + cores + activations",
        },
        confidence="analytic",
    )


def assert_resources_available(
    estimate: ResourceEstimate,
    profile: HardwareProfile,
    *,
    safety_factor: float = 1.15,
    require_disk: bool = True,
) -> None:
    """Refuse before allocating when the projection cannot fit (AC-013)."""
    required_ram = int(estimate.peak_bytes * safety_factor)
    available_ram = profile.memory.available_bytes
    if required_ram > available_ram:
        raise InsufficientResourcesError(
            "projected peak RAM exceeds available memory",
            hint=(
                "Use --block-budget to stream fewer layers at a time, free memory, "
                "or choose a smaller model."
            ),
            context={
                "required_bytes": required_ram,
                "available_bytes": available_ram,
                "deficit_bytes": required_ram - available_ram,
                "binding_resource": "ram",
                "safety_factor": safety_factor,
            },
        )
    if require_disk:
        required_disk = int(estimate.disk_artifact_bytes * safety_factor)
        if required_disk > profile.disk.free_bytes:
            raise InsufficientResourcesError(
                "projected artifact size exceeds free disk space",
                context={
                    "required_bytes": required_disk,
                    "available_bytes": profile.disk.free_bytes,
                    "deficit_bytes": required_disk - profile.disk.free_bytes,
                    "binding_resource": "disk",
                },
            )


def estimate_core_bytes(cores: list[Any], *, dtype_bytes: int | None = None) -> int:
    """Storage of a concrete core list; exact when ``dtype_bytes`` is omitted."""
    total = 0
    for core in cores:
        elements = int(core.numel())
        element_size = dtype_bytes if dtype_bytes is not None else int(core.element_size())
        total += elements * element_size
    return total


def layers_for(tensor_shape_pairs: list[tuple[int, int]], dtype: str = "float32") -> int:
    """Utility: total element count for a list of ``(out, in)`` layer shapes."""
    return sum(int(m) * int(n) for m, n in tensor_shape_pairs)


def gib(n_bytes: int) -> float:
    return n_bytes / (1024**3)


def describe(estimate: ResourceEstimate) -> str:
    return (
        f"peak≈{gib(estimate.peak_bytes):.2f} GiB, "
        f"source≈{gib(estimate.source_weights_bytes):.2f} GiB, "
        f"artifact≈{gib(estimate.disk_artifact_bytes):.2f} GiB"
    )


def ceil_blocks(n: int, block: int) -> int:
    return math.ceil(n / block) if block else n
