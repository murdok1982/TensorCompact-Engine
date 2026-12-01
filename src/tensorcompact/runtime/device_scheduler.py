"""Device placement policy (AC-143)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from tensorcompact.core.errors import DeviceUnavailableError

Placement = Literal["auto", "cpu", "cuda", "cuda:0"]


@dataclass
class DeviceScheduler:
    """Decides where each layer lives and reports the *realised* placement."""

    policy: Placement = "auto"
    assumed_bytes_per_param: int = 2
    vram_budget_bytes: int | None = None
    placement: dict[str, str] = field(default_factory=dict)

    def resolve_device(self) -> str:
        if self.policy in ("cpu",):
            return "cpu"
        if self.policy.startswith("cuda"):
            if not torch.cuda.is_available():
                raise DeviceUnavailableError(
                    f"device '{self.policy}' requested but CUDA is unavailable",
                    hint="Use --device cpu or provide a visible CUDA device.",
                )
            index = 0 if self.policy == "cuda" else int(self.policy.split(":")[1])
            if index >= torch.cuda.device_count():
                raise DeviceUnavailableError(f"cuda:{index} does not exist")
            return f"cuda:{index}"
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    def plan_layers(self, layers: list[tuple[str, int]]) -> dict[str, str]:
        """Assign devices by size under the VRAM budget, largest first."""
        device = self.resolve_device()
        assigned: dict[str, str] = {}
        used = 0
        for name, params in sorted(layers, key=lambda x: (-x[1], x[0])):
            size = params * self.assumed_bytes_per_param
            if (
                device.startswith("cuda")
                and self.vram_budget_bytes is not None
                and used + size > self.vram_budget_bytes
            ):
                assigned[name] = "cpu"
            else:
                assigned[name] = device
                used += size
        self.placement = assigned
        return assigned

    def apply(self, model: torch.nn.Module) -> dict[str, str]:
        layers = [
            (name, int(sum(p.numel() for p in m.parameters())))
            for name, m in model.named_children()
        ]
        plan = self.plan_layers(layers)
        for name, device in plan.items():
            child = getattr(model, name, None)
            if isinstance(child, torch.nn.Module):
                child.to(device)
        return plan

    def to_json(self) -> dict[str, Any]:
        return {"policy": self.policy, "realised": self.placement}
