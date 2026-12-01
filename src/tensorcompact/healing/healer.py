"""Healing orchestration: SFT / distillation with best-checkpoint selection."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from tensorcompact.core.config import HealingConfig
from tensorcompact.core.errors import TeacherImmutableError
from tensorcompact.core.provenance import sha256_json, sha256_tensors
from tensorcompact.healing.checkpoint_manager import CheckpointManager, TrainingState
from tensorcompact.healing.distillation import combined_loss, sft_loss
from tensorcompact.healing.training_scheduler import (
    EarlyStopping,
    build_optimizer,
    cosine_schedule,
    resolve_amp,
    trainable_parameters,
)


@dataclass
class HealingResult:
    steps: int
    initial_loss: float
    final_loss: float
    best_loss: float
    improvement: bool
    selected_checkpoint: str
    seconds: float
    history: list[float] = field(default_factory=list)
    teacher_untouched: bool = True

    def to_json(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "best_loss": self.best_loss,
            "improvement": self.improvement,
            "selected_checkpoint": self.selected_checkpoint,
            "seconds": self.seconds,
            "history": self.history,
            "teacher_untouched": self.teacher_untouched,
        }


def assert_teacher_immutable(teacher: torch.nn.Module, before_hash: str) -> None:
    """The teacher must never change (AC-122)."""
    if any(p.requires_grad for p in teacher.parameters()):
        raise TeacherImmutableError(
            "teacher parameters are trainable; the teacher must stay frozen"
        )
    after = sha256_tensors(p.detach() for p in teacher.parameters())
    if after != before_hash:
        raise TeacherImmutableError("teacher weights changed during healing")


def _evaluate(model: torch.nn.Module, batches: list[dict[str, torch.Tensor]]) -> float:
    was_training = model.training
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in batches:
            out = model(input_ids=batch["input_ids"], labels=batch["input_ids"])
            total += float(out.loss)
            count += 1
    model.train(was_training)
    return total / max(count, 1)


def heal(
    student: torch.nn.Module,
    teacher: torch.nn.Module | None,
    train_batches: list[dict[str, torch.Tensor]],
    val_batches: list[dict[str, torch.Tensor]],
    config: HealingConfig,
    *,
    out: Path | None = None,
    trainable_names: list[str] | None = None,
    seed: int = 0,
) -> HealingResult:
    """Run the healing loop; keeps the best validation checkpoint, honestly."""
    start = time.perf_counter()
    teacher_hash = ""
    if teacher is not None:
        for param in teacher.parameters():
            param.requires_grad_(False)
        teacher.eval()
        teacher_hash = sha256_tensors(p.detach() for p in teacher.parameters())

    params = trainable_parameters(student, trainable_names)
    optimizer = build_optimizer(params, lr=config.lr)
    total_steps = config.max_steps or (config.epochs * max(len(train_batches), 1))
    scheduler = cosine_schedule(optimizer, total_steps=total_steps)
    amp_dtype, use_amp = resolve_amp(config.amp)

    config_hash = sha256_json(config.model_dump(mode="json"))
    ckpt = CheckpointManager(out or Path(".") / ".healing", config_sha256=config_hash)
    state = TrainingState(config_sha256=config_hash)
    baseline = _evaluate(student, val_batches)
    best, best_state = baseline, "pre_healing"
    stopper = EarlyStopping(patience=config.early_stopping_patience)

    history: list[float] = []
    initial: float | None = None
    step = 0
    student.train()
    for _epoch in range(config.epochs):
        for batch in train_batches:
            if config.max_steps and step >= config.max_steps:
                break
            input_ids = batch["input_ids"]
            with torch.autocast("cpu", dtype=amp_dtype, enabled=use_amp and amp_dtype is not None):
                out_model = student(input_ids=input_ids)
                teacher_logits = None
                if teacher is not None and config.mode in ("logit", "combined"):
                    with torch.no_grad():
                        teacher_logits = teacher(input_ids=input_ids).logits.float()
                if config.mode == "sft" or (config.mode == "combined" and teacher_logits is None):
                    loss = sft_loss(out_model.logits, input_ids)
                else:
                    breakdown = combined_loss(
                        out_model.logits,
                        labels=input_ids,
                        teacher_logits=teacher_logits,
                        alpha=config.alpha,
                        temperature=config.temperature,
                        top_k=config.top_k,
                    )
                    loss = breakdown.total
            (loss / config.grad_accum).backward()
            if (step + 1) % config.grad_accum == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            step += 1
            value = float(loss.detach())
            history.append(value)
            if initial is None:
                initial = value

            if step % max(1, total_steps // 5) == 0 or step == total_steps:
                validation = _evaluate(student, val_batches)
                if validation < best - 1e-6:
                    best = validation
                    best_state = f"step_{step}"
                    ckpt.save(student, optimizer, scheduler, state, metric=validation)
                if stopper.step(validation):
                    break
        if stopper.stopped:
            break

    if teacher is not None:
        assert_teacher_immutable(teacher, teacher_hash)

    improvement = best < baseline - 1e-6
    return HealingResult(
        steps=step,
        initial_loss=initial if initial is not None else float("nan"),
        final_loss=history[-1] if history else float("nan"),
        best_loss=best,
        improvement=improvement,
        selected_checkpoint=best_state if improvement else "pre_healing",
        seconds=time.perf_counter() - start,
        history=history[-50:],
        teacher_untouched=True,
    )
