"""Quantization backend registry with honest capability reporting (AC-133)."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from tensorcompact.core.registry import Registry
from tensorcompact.quantizer.group_quantization import (
    QuantizedTensor,
    dequantize,
    quantize_affine,
    quantize_symmetric,
)
from tensorcompact.quantizer.nf4 import dequantize_nf4, quantize_nf4

backends: Registry[QuantBackend] = Registry("quantization backend")


class QuantBackend(Protocol):
    name: str
    reference_fallback: bool

    def available(self) -> tuple[bool, str | None]: ...

    def quantize(self, weight: torch.Tensor, *, bits: int, group_size: int) -> QuantizedTensor: ...

    def dequantize(self, qt: QuantizedTensor) -> torch.Tensor: ...


@dataclass
class TorchReferenceBackend:
    """Pure PyTorch path: correct, portable, and deliberately labelled slow."""

    name: str = "torch_reference"
    reference_fallback: bool = True

    def available(self) -> tuple[bool, str | None]:
        return True, None

    def quantize(self, weight: torch.Tensor, *, bits: int, group_size: int) -> QuantizedTensor:
        if bits == 4 and group_size == 64:
            return quantize_nf4(weight, block_size=group_size)
        return quantize_affine(weight, bits=bits, group_size=group_size)

    def dequantize(self, qt: QuantizedTensor) -> torch.Tensor:
        return dequantize_nf4(qt) if qt.scheme == "nf4" else dequantize(qt)


@dataclass
class BitsAndBytesBackend:
    name: str = "bitsandbytes"
    reference_fallback: bool = False

    def available(self) -> tuple[bool, str | None]:
        if importlib.util.find_spec("bitsandbytes") is None:
            return False, "bitsandbytes_not_installed"
        try:  # pragma: no cover - optional dependency
            import bitsandbytes  # noqa: F401

            return True, None
        except Exception as exc:  # pragma: no cover
            return False, f"import_failed:{type(exc).__name__}"

    def quantize(self, weight: torch.Tensor, *, bits: int, group_size: int) -> QuantizedTensor:
        # A real kernel path would plug in here; until then we refuse rather than
        # pretend. The reference backend is always available.
        raise NotImplementedError(
            "bitsandbytes quantization kernels are not wired yet; "
            "use backend='torch_reference' (labelled as a reference path)."
        )

    def dequantize(self, qt: QuantizedTensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError


backends.put("torch_reference", TorchReferenceBackend())
backends.put("bitsandbytes", BitsAndBytesBackend())


def resolve(name: str, *, strict: bool = False) -> tuple[QuantBackend, bool, str | None]:
    """Return ``(backend, reference_fallback, reason)``."""
    backend = backends.get(name)
    ok, reason = backend.available()
    if ok:
        return backend, backend.reference_fallback, None
    if strict:
        from tensorcompact.core.errors import BackendUnavailableError

        raise BackendUnavailableError(
            f"quantization backend '{name}' is unavailable: {reason}",
            hint="Use --quant-backend torch_reference (reference path).",
        )
    fallback = backends.get("torch_reference")
    return fallback, True, reason


def capabilities() -> dict[str, Any]:
    return {
        name: {
            "available": backend.available()[0],
            "reason": backend.available()[1],
            "reference_fallback": backend.reference_fallback,
        }
        for name, backend in backends
    }


__all__ = [
    "BitsAndBytesBackend",
    "QuantBackend",
    "TorchReferenceBackend",
    "backends",
    "capabilities",
    "quantize_symmetric",
    "resolve",
]
