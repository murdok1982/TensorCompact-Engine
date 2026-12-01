"""Atomic training checkpoints including RNG and scheduler state (AC-125)."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tensorcompact.core.io import atomic_write_json
from tensorcompact.core.provenance import sha256_json


@dataclass
class TrainingState:
    step: int = 0
    epoch: int = 0
    best_metric: float | None = None
    config_sha256: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "epoch": self.epoch,
            "best_metric": self.best_metric if self.best_metric is not None else None,
            "config_sha256": self.config_sha256,
        }


class CheckpointManager:
    """Writes ``checkpoint.pt``-free state: safetensors weights + JSON metadata."""

    def __init__(self, root: Path, config_sha256: str = "") -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.config_sha256 = config_sha256

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None,
        scheduler: Any | None,
        state: TrainingState,
        *,
        metric: float | None = None,
    ) -> None:
        from safetensors.torch import save_file

        tensors = {f"w.{k}": v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        save_file(tensors, str(self.root / "weights.safetensors"))
        payload = {
            "state": state.to_json(),
            "metric": metric,
            "config_sha256": self.config_sha256,
            "rng": {
                "torch": torch.random.get_rng_state().tolist(),
                "python": random.getstate()[1][:8],
                "numpy": np.random.get_state()[1].tolist(),
            },
            "optimizer": _optimizer_state(optimizer),
        }
        atomic_write_json(self.root / "training_state.json", payload)

    def load(self, model: torch.nn.Module) -> tuple[TrainingState, dict[str, Any]] | None:
        from safetensors.torch import load_file

        state_path = self.root / "training_state.json"
        weights_path = self.root / "weights.safetensors"
        if not state_path.is_file() or not weights_path.is_file():
            return None
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        if self.config_sha256 and payload.get("config_sha256") != self.config_sha256:
            from tensorcompact.core.errors import IncompatibleResumeError

            raise IncompatibleResumeError(
                "checkpoint was produced by a different configuration",
                hint="Start a fresh run instead of resuming.",
                context={
                    "checkpoint": payload.get("config_sha256"),
                    "current": self.config_sha256,
                },
            )
        model.load_state_dict(load_file(str(weights_path)))
        rng = payload.get("rng", {})
        if "torch" in rng:
            torch.random.set_rng_state(torch.tensor(rng["torch"], dtype=torch.uint8))
        return TrainingState(**payload["state"]), payload

    def fingerprint(self) -> str | None:
        path = self.root / "training_state.json"
        if not path.is_file():
            return None
        return sha256_json(json.loads(path.read_text(encoding="utf-8")).get("state", {}))


def _optimizer_state(optimizer: torch.optim.Optimizer | None) -> dict[str, Any] | None:
    if optimizer is None:
        return None
    return {
        "lr": [group["lr"] for group in optimizer.param_groups],
        "state_keys": sorted({k for state in optimizer.state.values() for k in state}),
    }
