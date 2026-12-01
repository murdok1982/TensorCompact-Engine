"""CPU / RAM / disk / GPU discovery (SPEC §3 F-02)."""

from __future__ import annotations

import platform
import shutil
from pathlib import Path

import psutil
import torch

from tensorcompact.hardware.backend_capabilities import probe_all
from tensorcompact.hardware.hardware_profile import (
    CpuInfo,
    DiskInfo,
    GpuInfo,
    GpuSummary,
    HardwareProfile,
    MemoryInfo,
)


def _cpu_model() -> tuple[str | None, str | None]:
    try:
        info = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        for line in info.splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip(), None
        return None, "model_name_absent"
    except OSError:
        return None, "proc_cpuinfo_unreadable"


def _gpu_summary() -> GpuSummary:
    if not torch.cuda.is_available():
        return GpuSummary(devices=[], reason="cuda_unavailable")

    devices: list[GpuInfo] = []
    for index in range(torch.cuda.device_count()):  # pragma: no cover - gpu only
        props = torch.cuda.get_device_properties(index)
        devices.append(
            GpuInfo(
                index=index,
                name=props.name,
                total_memory_bytes=int(props.total_memory),
                capability=(int(props.major), int(props.minor)),
                driver=str(getattr(props, "driver_version", "") or "") or None,
            )
        )
    return GpuSummary(
        devices=devices,
        cuda_version=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version()
        if torch.backends.cudnn.is_available()
        else None,
    )


def detect_hardware(
    *,
    workdir: Path | None = None,
    probe_backends: bool = True,
) -> HardwareProfile:
    """Build a :class:`HardwareProfile` from actual measurements."""
    model, reason = _cpu_model()
    vm = psutil.virtual_memory()
    target = (workdir or Path.cwd()).resolve()
    try:
        usage = shutil.disk_usage(target)
        disk = DiskInfo(
            workdir=str(target), free_bytes=int(usage.free), total_bytes=int(usage.total)
        )
    except OSError:
        disk = DiskInfo(workdir=str(target), free_bytes=0, total_bytes=0)

    return HardwareProfile(
        cpu=CpuInfo(
            model=model,
            reason=reason,
            physical_cores=max(1, psutil.cpu_count(logical=False) or 1),
            logical_cores=max(1, psutil.cpu_count(logical=True) or 1),
            architecture=platform.machine(),
        ),
        memory=MemoryInfo(total_bytes=int(vm.total), available_bytes=int(vm.available)),
        disk=disk,
        gpu=_gpu_summary(),
        capabilities=probe_all() if probe_backends else {},
    )
