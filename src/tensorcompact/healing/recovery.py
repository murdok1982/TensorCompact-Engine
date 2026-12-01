"""Resume helpers for interrupted healing runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tensorcompact.core.errors import IncompatibleResumeError
from tensorcompact.healing.checkpoint_manager import CheckpointManager, TrainingState


def discover_checkpoint(root: Path) -> dict[str, Any]:
    manager = CheckpointManager(root)
    fingerprint = manager.fingerprint()
    return {
        "root": str(root),
        "exists": fingerprint is not None,
        "fingerprint": fingerprint,
    }


def resume(root: Path, model: object, *, config_sha256: str = "") -> TrainingState | None:
    manager = CheckpointManager(root, config_sha256=config_sha256)
    loaded = manager.load(model)  # type: ignore[arg-type]
    return loaded[0] if loaded else None


def require_compatible(root: Path, expected: str) -> None:
    manager = CheckpointManager(root, config_sha256=expected)
    if not (root / "training_state.json").is_file():
        return
    state = manager.fingerprint()
    if state is None:
        raise IncompatibleResumeError("checkpoint exists but has no state fingerprint")
