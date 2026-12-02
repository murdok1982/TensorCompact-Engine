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

        optimizer_payload: dict[str, Any] | None = None
        if optimizer is not None:
            optimizer_payload = _save_optimizer(optimizer, self.root)
        scheduler_state = scheduler.state_dict() if scheduler is not None else None
        numpy_state = np.random.get_state()
        payload = {
            "state": state.to_json(),
            "metric": metric,
            "config_sha256": self.config_sha256,
            "rng": {
                "torch": torch.random.get_rng_state().tolist(),
                "python": list(random.getstate()),
                "numpy": {
                    "name": numpy_state[0],
                    "keys": numpy_state[1].tolist(),
                    "pos": numpy_state[2],
                    "has_gauss": numpy_state[3],
                    "cached_gaussian": numpy_state[4],
                },
            },
            "optimizer": optimizer_payload,
            "scheduler": scheduler_state,
        }
        atomic_write_json(self.root / "training_state.json", payload)

    def load(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
    ) -> tuple[TrainingState, dict[str, Any]] | None:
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
        saved_weights = load_file(str(weights_path))
        model.load_state_dict(
            {key.removeprefix("w."): value for key, value in saved_weights.items()}
        )
        rng = payload.get("rng", {})
        if "torch" in rng:
            torch.random.set_rng_state(torch.tensor(rng["torch"], dtype=torch.uint8))
        python_state = rng.get("python")
        if isinstance(python_state, list) and len(python_state) == 3:
            random.setstate((python_state[0], tuple(python_state[1]), python_state[2]))
        numpy_state = rng.get("numpy")
        if isinstance(numpy_state, dict):
            np.random.set_state(
                (
                    numpy_state["name"],
                    np.array(numpy_state["keys"], dtype=np.uint32),
                    numpy_state["pos"],
                    numpy_state["has_gauss"],
                    numpy_state["cached_gaussian"],
                )
            )
        if optimizer is not None and payload.get("optimizer") is not None:
            _restore_optimizer(optimizer, payload["optimizer"], self.root)
        if scheduler is not None and payload.get("scheduler") is not None:
            scheduler.load_state_dict(payload["scheduler"])
        return TrainingState(**payload["state"]), payload

    def fingerprint(self) -> str | None:
        path = self.root / "training_state.json"
        if not path.is_file():
            return None
        return sha256_json(json.loads(path.read_text(encoding="utf-8")).get("state", {}))


def _save_optimizer(optimizer: torch.optim.Optimizer, root: Path) -> dict[str, Any]:
    """Persist optimizer tensors in safetensors and scalars in JSON (no pickle)."""
    from safetensors.torch import save_file

    state_dict = optimizer.state_dict()
    tensors: dict[str, torch.Tensor] = {}
    scalars: dict[str, dict[str, Any]] = {}
    for param_id, values in state_dict["state"].items():
        for key, value in values.items():
            if torch.is_tensor(value):
                tensors[f"opt.{param_id}.{key}"] = value.detach().cpu().contiguous()
            else:
                scalars.setdefault(str(param_id), {})[key] = value
    if tensors:
        save_file(tensors, str(root / "optimizer.safetensors"))
    return {
        "param_groups": state_dict["param_groups"],
        "scalars": scalars,
        "has_tensors": bool(tensors),
    }


def _restore_optimizer(
    optimizer: torch.optim.Optimizer, payload: dict[str, Any], root: Path
) -> None:
    from safetensors.torch import load_file

    state: dict[int, dict[str, Any]] = {}
    for param_id, values in payload.get("scalars", {}).items():
        state.setdefault(int(param_id), {}).update(values)
    if payload.get("has_tensors"):
        for key, tensor in load_file(str(root / "optimizer.safetensors")).items():
            _prefix, param_id, name = key.split(".", 2)
            state.setdefault(int(param_id), {})[name] = tensor
    optimizer.load_state_dict({"state": state, "param_groups": payload["param_groups"]})
