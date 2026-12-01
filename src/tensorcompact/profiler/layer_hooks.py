"""Forward hooks with guaranteed cleanup (AC-080)."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any, Literal, cast

import torch


class HookManager:
    """Registers forward hooks and always removes them, even on exception."""

    def __init__(self) -> None:
        self._handles: list[Any] = []

    def register(self, module: torch.nn.Module, fn: Any) -> None:
        self._handles.append(module.register_forward_hook(fn))

    def remove_all(self) -> None:
        while self._handles:
            handle = self._handles.pop()
            handle.remove()

    def __enter__(self) -> HookManager:
        return self

    def __exit__(self, *_: object) -> Literal[False]:
        self.remove_all()
        return False

    def __len__(self) -> int:
        return len(self._handles)


@contextlib.contextmanager
def patched_weight(module: torch.nn.Module, new_weight: torch.Tensor) -> Iterator[None]:
    """Temporarily substitute a linear layer's weight, restoring it afterwards."""
    if not hasattr(module, "weight"):
        raise TypeError(f"{type(module).__name__} has no weight attribute")
    weight = cast("torch.Tensor", module.weight)
    original = weight.data
    target_dtype = weight.dtype
    target_device = weight.device
    try:
        weight.data = new_weight.to(dtype=target_dtype, device=target_device)
        yield
    finally:
        weight.data = original


def module_parameter_count(model: torch.nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters())


def weight_fingerprint(model: torch.nn.Module) -> str:
    """Hash of all weights, used to prove profiling does not mutate the model."""
    from tensorcompact.core.provenance import sha256_tensors

    return sha256_tensors(p.detach() for p in model.parameters())
