"""Healing checkpoints restore weights, optimizer, scheduler and RNG (AC-125)."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorcompact.core.errors import IncompatibleResumeError
from tensorcompact.healing.checkpoint_manager import CheckpointManager, TrainingState


def _build() -> tuple[torch.nn.Module, torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    return model, optimizer, scheduler


@pytest.mark.integration
def test_resume_restores_optimizer_scheduler_and_rng(tmp_path: Path) -> None:
    model, optimizer, scheduler = _build()
    state = TrainingState(step=2, epoch=1, best_metric=0.5, config_sha256="cfg")
    for _ in range(2):
        optimizer.zero_grad()
        loss = model(torch.ones(1, 4)).sum()
        loss.backward()
        optimizer.step()
        scheduler.step()

    manager = CheckpointManager(tmp_path / "ckpt", config_sha256="cfg")
    manager.save(model, optimizer, scheduler, state, metric=0.5)
    saved_torch_rng = torch.random.get_rng_state().clone()
    saved_python_rng = random.getstate()
    saved_numpy_rng = np.random.get_state()

    resumed_model, resumed_optimizer, resumed_scheduler = _build()
    resumed_model.load_state_dict(model.state_dict())
    loaded = manager.load(resumed_model, resumed_optimizer, resumed_scheduler)
    assert loaded is not None
    resumed_state, _payload = loaded
    assert resumed_state.step == 2 and resumed_state.epoch == 1
    assert resumed_scheduler.last_epoch == scheduler.last_epoch
    assert torch.equal(torch.random.get_rng_state(), saved_torch_rng)
    assert random.getstate() == saved_python_rng
    resumed_numpy = np.random.get_state()
    assert resumed_numpy[0] == saved_numpy_rng[0]
    assert int(resumed_numpy[2]) == int(saved_numpy_rng[2])

    original = optimizer.state_dict()["state"]
    restored = resumed_optimizer.state_dict()["state"]
    assert original.keys() == restored.keys()
    for param_id in original:
        for key, value in original[param_id].items():
            if torch.is_tensor(value):
                assert torch.equal(value, restored[param_id][key])

    # One more identical step must match the uninterrupted run exactly.
    for target_model, target_optimizer in ((model, optimizer), (resumed_model, resumed_optimizer)):
        target_optimizer.zero_grad()
        target_model(torch.ones(1, 4)).sum().backward()
        target_optimizer.step()
    for left, right in zip(model.parameters(), resumed_model.parameters(), strict=True):
        assert torch.allclose(left, right, atol=1e-7, rtol=0)


@pytest.mark.integration
def test_resume_refuses_a_different_config(tmp_path: Path) -> None:
    model, optimizer, scheduler = _build()
    CheckpointManager(tmp_path / "ckpt", config_sha256="cfg").save(
        model, optimizer, scheduler, TrainingState(config_sha256="cfg")
    )
    fresh, _opt, _sched = _build()
    with pytest.raises(IncompatibleResumeError):
        CheckpointManager(tmp_path / "ckpt", config_sha256="other").load(fresh)
