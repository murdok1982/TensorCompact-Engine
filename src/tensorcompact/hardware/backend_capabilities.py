"""Capability probes.

Every capability is *probed*; an unavailable one is reported with a reason
instead of being assumed present or absent.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import torch

from tensorcompact.hardware.hardware_profile import CapabilityInfo


def probe_bf16() -> CapabilityInfo:
    if torch.cuda.is_available():  # pragma: no cover - gpu only
        major, _minor = torch.cuda.get_device_capability(0)
        if major >= 8:
            return CapabilityInfo(available=True, reason="ampere_or_newer")
        return CapabilityInfo(available=False, reason="gpu_arch_below_ampere")
    # CPU bf16 is emulated: mathematically available, practically slow.
    return CapabilityInfo(available=True, reason="cpu_emulated", version=None)


def probe_fp16() -> CapabilityInfo:
    if torch.cuda.is_available():  # pragma: no cover
        return CapabilityInfo(available=True, reason="cuda")
    return CapabilityInfo(available=True, reason="cpu_emulated")


def probe_torch_compile() -> CapabilityInfo:
    if not hasattr(torch, "compile"):
        return CapabilityInfo(available=False, reason="torch_compile_missing")
    return CapabilityInfo(available=True, version=torch.__version__)


def probe_triton() -> CapabilityInfo:
    if not torch.cuda.is_available():
        return CapabilityInfo(available=False, reason="cuda_unavailable")
    if importlib.util.find_spec("triton") is None:
        return CapabilityInfo(available=False, reason="triton_not_installed")
    try:  # pragma: no cover - gpu only
        import triton

        return CapabilityInfo(available=True, version=getattr(triton, "__version__", None))
    except Exception as exc:  # pragma: no cover
        return CapabilityInfo(available=False, reason=f"import_failed:{type(exc).__name__}")


def probe_bitsandbytes() -> CapabilityInfo:
    if importlib.util.find_spec("bitsandbytes") is None:
        return CapabilityInfo(available=False, reason="bitsandbytes_not_installed")
    try:  # pragma: no cover - optional
        import bitsandbytes as bnb

        return CapabilityInfo(available=True, version=getattr(bnb, "__version__", None))
    except Exception as exc:  # pragma: no cover
        return CapabilityInfo(available=False, reason=f"import_failed:{type(exc).__name__}")


def probe_transformers() -> CapabilityInfo:
    if importlib.util.find_spec("transformers") is None:
        return CapabilityInfo(available=False, reason="transformers_not_installed")
    import transformers

    return CapabilityInfo(available=True, version=transformers.__version__)


def probe_all() -> dict[str, CapabilityInfo]:
    return {
        "torch_compile": probe_torch_compile(),
        "triton": probe_triton(),
        "bitsandbytes": probe_bitsandbytes(),
        "transformers": probe_transformers(),
        "bf16": probe_bf16(),
        "fp16": probe_fp16(),
        "cuda": CapabilityInfo(
            available=torch.cuda.is_available(),
            reason=None if torch.cuda.is_available() else "cuda_unavailable",
            version=torch.version.cuda,
        ),
    }


def summarise(caps: dict[str, CapabilityInfo]) -> list[dict[str, Any]]:
    return [
        {"name": name, "available": c.available, "reason": c.reason, "version": c.version}
        for name, c in sorted(caps.items())
    ]
