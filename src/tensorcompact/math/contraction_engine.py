"""Contraction backends and path selection (SPEC §6.9, ARCHITECTURE §10).

Requesting an unavailable backend raises; it never silently degrades to CPU.
Capabilities are *probed*, never assumed.
"""

from __future__ import annotations

import importlib.util
import math
import platform
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from tensorcompact.core.errors import BackendUnavailableError, InvalidMPOShapeError
from tensorcompact.core.registry import Registry
from tensorcompact.core.types import Backend, Capability
from tensorcompact.math.tensorize import TensorShape, pad_input

backends: Registry[ContractionBackend] = Registry("contraction backend")


@dataclass(frozen=True)
class ContractPath:
    """A concrete contraction strategy with its estimated cost."""

    chunk_tokens: int
    flops: int
    peak_bytes: int


class ContractionBackend(Protocol):
    name: str

    def capability(self) -> Capability: ...

    def contract(
        self,
        x: torch.Tensor,
        cores: list[torch.Tensor],
        shape: TensorShape,
        *,
        chunk_tokens: int | None = None,
    ) -> torch.Tensor: ...


def _eager_contract(
    x: torch.Tensor,
    cores: list[torch.Tensor],
    shape: TensorShape,
    chunk_tokens: int | None = None,
) -> torch.Tensor:
    lead = x.shape[:-1]
    flat = x.reshape(-1, shape.logical_in)
    if flat.shape[0] == 0:
        return flat.new_zeros((0, shape.logical_out)).reshape(*lead, shape.logical_out)
    size = chunk_tokens or flat.shape[0]
    outs = []
    for start in range(0, flat.shape[0], max(size, 1)):
        outs.append(_contract_once(flat[start : start + size], cores, shape))
    return torch.cat(outs).reshape(*lead, shape.logical_out)


def _contract_once(x: torch.Tensor, cores: list[torch.Tensor], shape: TensorShape) -> torch.Tensor:
    batch = x.shape[0]
    acc = pad_input(x, shape).reshape(batch, 1, shape.padded_in, 1)
    for k, core in enumerate(cores):
        m, n = shape.out_factors[k], shape.in_factors[k]
        m_done, n_rest, r_prev = acc.shape[1], acc.shape[2], acc.shape[3]
        viewed = acc.reshape(batch, m_done, n, n_rest // n, r_prev)
        acc = torch.einsum("boiqp,puia->bouqa", viewed, core)
        acc = acc.reshape(batch, m_done * m, n_rest // n, core.shape[-1])
    if acc.shape[2] != 1 or acc.shape[3] != 1:
        raise InvalidMPOShapeError("contraction did not collapse bond dimensions")
    return acc.reshape(batch, shape.padded_out)[:, : shape.logical_out]


class EagerBackend:
    """Reference implementation: correct first, fast later."""

    name = "eager"

    def capability(self) -> Capability:
        return Capability(name=self.name, available=True, version=torch.__version__)

    def contract(
        self,
        x: torch.Tensor,
        cores: list[torch.Tensor],
        shape: TensorShape,
        *,
        chunk_tokens: int | None = None,
    ) -> torch.Tensor:
        return _eager_contract(x, cores, shape, chunk_tokens)


class CompileBackend:
    """``torch.compile`` wrapper, gated by a real smoke test."""

    name = "compile"

    def __init__(self, backend: ContractionBackend | None = None) -> None:
        self._inner = backend or EagerBackend()
        self._compiled: Any = None

    def capability(self) -> Capability:
        if not hasattr(torch, "compile"):
            return Capability(name=self.name, available=False, reason="torch.compile_missing")
        try:
            fn = torch.compile(self._inner.contract, dynamic=True)
            shape = _smoke_shape()
            cores = _smoke_cores(shape)
            x = torch.randn(2, shape.logical_in)
            out = fn(x, cores, shape)
            if not torch.isfinite(out).all():
                return Capability(name=self.name, available=False, reason="smoke_test_non_finite")
            self._compiled = fn
            return Capability(name=self.name, available=True, version=torch.__version__)
        except Exception as exc:  # pragma: no cover - depends on torch build
            return Capability(
                name=self.name, available=False, reason=f"smoke_test_failed:{type(exc).__name__}"
            )

    def contract(
        self,
        x: torch.Tensor,
        cores: list[torch.Tensor],
        shape: TensorShape,
        *,
        chunk_tokens: int | None = None,
    ) -> torch.Tensor:
        if self._compiled is None:
            raise BackendUnavailableError(
                "compile backend was not initialised; call capability() first"
            )
        return self._compiled(x, cores, shape, chunk_tokens=chunk_tokens)


class TritonBackend:
    """Declared, capability-gated; no kernel ships until a GPU runner verifies it."""

    name = "triton"

    def capability(self) -> Capability:
        if not torch.cuda.is_available():
            return Capability(name=self.name, available=False, reason="cuda_unavailable")
        if importlib.util.find_spec("triton") is None:
            return Capability(name=self.name, available=False, reason="triton_not_installed")
        try:
            import triton  # pragma: no cover - optional

            return Capability(name=self.name, available=True, version=triton.__version__)
        except Exception as exc:  # pragma: no cover
            return Capability(
                name=self.name, available=False, reason=f"import_failed:{type(exc).__name__}"
            )

    def contract(self, *args: object, **kwargs: object) -> torch.Tensor:  # pragma: no cover
        raise BackendUnavailableError(
            "the Triton contraction kernel is not shipped: no GPU runner has verified it (AC-073)",
            hint="Use backend='eager' or 'compile'. This is intentional, not a bug.",
        )


class CudaBackend:
    name = "cuda"

    def capability(self) -> Capability:
        return Capability(
            name=self.name,
            available=False,
            reason="compiled_extension_not_installed",
        )

    def contract(self, *args: object, **kwargs: object) -> torch.Tensor:  # pragma: no cover
        raise BackendUnavailableError("no CUDA extension is installed")


def _smoke_shape() -> TensorShape:
    from tensorcompact.math.tensorize import from_factors

    return from_factors((4, 4), (4, 4), 16, 16)


def _smoke_cores(shape: TensorShape) -> list[torch.Tensor]:
    return [
        torch.randn(1, shape.out_factors[0], shape.in_factors[0], 2),
        torch.randn(2, shape.out_factors[1], shape.in_factors[1], 1),
    ]


backends.put("eager", EagerBackend())
backends.put("compile", CompileBackend())
backends.put("triton", TritonBackend())
backends.put("cuda", CudaBackend())


def capabilities() -> dict[str, Capability]:
    return {name: backend.capability() for name, backend in backends}


def resolve_backend(
    name: Backend | str, *, strict: bool = True
) -> tuple[ContractionBackend, Capability]:
    """Return a usable backend, or raise when the request cannot be honoured."""
    if name == Backend.AUTO:
        for candidate in ("eager", "compile"):
            backend = backends.get(candidate)
            cap = backend.capability()
            if cap.available:
                return backend, cap
        raise BackendUnavailableError("no contraction backend is available")

    backend = backends.get(str(name))
    cap = backend.capability()
    if cap.available:
        return backend, cap
    if strict:
        raise BackendUnavailableError(
            f"backend '{name}' is unavailable: {cap.reason}",
            context={"backend": str(name), "reason": cap.reason},
        )
    eager = backends.get("eager")
    return eager, Capability(name="eager", available=True, reason=f"substituted_for:{name}")


def estimate_paths(
    shape: TensorShape,
    ranks: tuple[int, ...],
    *,
    batch_tokens: int,
    temp_budget_bytes: int | None,
    bytes_per_element: int = 4,
) -> list[ContractPath]:
    """Enumerate contraction chunk sizes satisfying the temporary-memory budget."""
    flops_per_token = 0
    peak_per_token = 0
    prefix = 1
    for k in range(shape.order):
        prefix *= shape.out_factors[k]
        flops_per_token += 2 * prefix * shape.in_factors[k] * ranks[k] * ranks[k + 1]
        peak_per_token = max(peak_per_token, prefix * ranks[k + 1])

    if temp_budget_bytes is None or peak_per_token == 0:
        return [
            ContractPath(
                chunk_tokens=batch_tokens,
                flops=flops_per_token * batch_tokens,
                peak_bytes=peak_per_token * bytes_per_element * batch_tokens,
            )
        ]

    max_tokens = max(1, temp_budget_bytes // max(peak_per_token * bytes_per_element, 1))
    chunk = min(batch_tokens, max_tokens)
    chunks = math.ceil(batch_tokens / chunk)
    peak = peak_per_token * bytes_per_element * chunk
    return [
        ContractPath(
            chunk_tokens=chunk, flops=flops_per_token * batch_tokens, peak_bytes=peak * chunks
        )
    ]


def select_path(paths: list[ContractPath]) -> ContractPath:
    """Pick the path with the lowest estimated peak, then the fewest FLOPs."""
    return min(paths, key=lambda p: (p.peak_bytes, p.flops))


def contract(
    x: torch.Tensor,
    cores: list[torch.Tensor],
    shape: TensorShape,
    *,
    backend: Backend | str = Backend.EAGER,
    strict: bool = True,
    chunk_tokens: int | None = None,
) -> torch.Tensor:
    impl, _cap = resolve_backend(backend, strict=strict)
    return impl.contract(x, cores, shape, chunk_tokens=chunk_tokens)


def describe_platform() -> dict[str, object]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
    }
