"""Optimizer / scheduler / early-stopping construction (SPEC §3 F-14)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class EarlyStopping:
    patience: int = 2
    min_delta: float = 1e-4
    best: float = float("inf")
    counter: int = 0
    stopped: bool = False
    history: list[float] = field(default_factory=list)

    def step(self, value: float) -> bool:
        self.history.append(value)
        if value < self.best - self.min_delta:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stopped = True
        return self.stopped


def trainable_parameters(
    model: torch.nn.Module, names: list[str] | None = None
) -> list[torch.nn.Parameter]:
    """Freeze everything, then unfreeze only the declared components (AC-126)."""
    for param in model.parameters():
        param.requires_grad_(False)
    trains: list[torch.nn.Parameter] = []
    for module_name, module in model.named_modules():
        if names is not None and not any(module_name.startswith(n) for n in names):
            continue
        if module_name == "" and names:
            continue
        for param in module.parameters(recurse=False):
            param.requires_grad_(True)
            trains.append(param)
    return trains


def build_optimizer(
    params: list[torch.nn.Parameter], *, lr: float, weight_decay: float = 0.0
) -> torch.optim.AdamW:
    if not params:
        raise ValueError("no trainable parameters were selected")
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def cosine_schedule(
    optimizer: torch.optim.Optimizer, *, total_steps: int, warmup_steps: int = 0
) -> torch.optim.lr_scheduler.LambdaLR:
    total_steps = max(total_steps, 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def resolve_amp(amp: str) -> tuple[torch.dtype | None, bool]:
    """Return ``(dtype, use_autocast)`` with a safe CPU fallback."""
    if amp == "off":
        return None, False
    if amp == "bf16":
        return torch.bfloat16, True
    if amp == "fp16":
        if torch.cuda.is_available():  # pragma: no cover
            return torch.float16, True
        return None, False
    # auto
    if torch.cuda.is_available():  # pragma: no cover
        major = torch.cuda.get_device_capability(0)[0]
        return (torch.bfloat16 if major >= 8 else torch.float16), True
    return None, False


def gradient_norm(params: list[torch.nn.Parameter]) -> float:
    total = 0.0
    for param in params:
        if param.grad is not None:
            total += float(param.grad.detach().pow(2).sum())
    return math.sqrt(total)


def describe(model: torch.nn.Module) -> dict[str, Any]:
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    total = sum(int(p.numel()) for p in model.parameters())
    return {"trainable_params": trainable, "total_params": total}
