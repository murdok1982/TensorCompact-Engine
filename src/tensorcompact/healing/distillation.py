"""Distillation and SFT objectives (SPEC §6.11, AC-121)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100


@dataclass
class LossBreakdown:
    total: torch.Tensor
    kl: torch.Tensor | None
    ce: torch.Tensor | None
    retained_mass: float | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "total": float(self.total.detach()),
            "kl": float(self.kl.detach()) if self.kl is not None else None,
            "ce": float(self.ce.detach()) if self.ce is not None else None,
            "retained_mass": self.retained_mass,
        }


def shifted(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal-LM shift: predict token ``t+1`` from position ``t``."""
    return logits[:, :-1, :].contiguous(), labels[:, 1:].contiguous()


def sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy with ``ignore_index`` over shifted logits."""
    logit, target = shifted(logits, labels)
    return F.cross_entropy(
        logit.reshape(-1, logit.size(-1)).float(),
        target.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )


def kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """``T^2 * KL(teacher || student)`` with batchmean reduction."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"logit shapes differ: student {tuple(student_logits.shape)} vs "
            f"teacher {tuple(teacher_logits.shape)}"
        )
    t = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
    s = F.log_softmax(student_logits.float() / temperature, dim=-1)
    per_position = (t.exp() * (t - s)).sum(dim=-1)
    if mask is not None:
        valid = mask.reshape(-1) > 0
        per_position = per_position.reshape(-1)[valid]
    if per_position.numel() == 0:
        return student_logits.sum() * 0.0
    return per_position.mean() * (temperature**2)


def topk_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    k: int,
    temperature: float = 2.0,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Restricted-support distillation. Returns ``(loss, retained_mass)``.

    This is **not** equivalent to full-distribution KL (SPEC §6.11); the caller
    must record ``approximation="top_k"``.
    """
    probs = F.softmax(teacher_logits.float() / temperature, dim=-1)
    topk = torch.topk(probs, k=min(k, probs.shape[-1]), dim=-1)
    indices = topk.indices
    teacher_top = topk.values
    student_log = F.log_softmax(student_logits.float() / temperature, dim=-1)
    student_top = torch.gather(student_log, -1, indices)
    per_position = -(teacher_top * student_top).sum(dim=-1)
    retained = float(teacher_top.sum(dim=-1).mean())
    if mask is not None:
        valid = mask.reshape(-1) > 0
        per_position = per_position.reshape(-1)[valid]
    if per_position.numel() == 0:
        return student_logits.sum() * 0.0, retained
    return per_position.mean() * (temperature**2), retained


def combined_loss(
    student_logits: torch.Tensor,
    *,
    labels: torch.Tensor | None = None,
    teacher_logits: torch.Tensor | None = None,
    alpha: float = 0.5,
    temperature: float = 2.0,
    top_k: int | None = None,
    mask: torch.Tensor | None = None,
) -> LossBreakdown:
    """``alpha * KD + (1 - alpha) * CE`` (SPEC §6.11)."""
    if teacher_logits is None and labels is None:
        raise ValueError("at least one of teacher_logits/labels is required")
    kl_term = None
    retained = None
    total = None
    if teacher_logits is not None:
        if top_k:
            kl_term, retained = topk_kl_loss(
                student_logits, teacher_logits, k=top_k, temperature=temperature, mask=mask
            )
        else:
            student = (
                student_logits[:, -teacher_logits.shape[1] :, :]
                if student_logits.shape[1] != teacher_logits.shape[1]
                else student_logits
            )
            kl_term = kl_loss(student, teacher_logits, temperature=temperature, mask=mask)
        total = alpha * kl_term
    ce_term = None
    if labels is not None:
        ce_term = sft_loss(student_logits, labels)
        total = (1 - alpha) * ce_term if total is None else total + (1 - alpha) * ce_term
    if total is None:  # pragma: no cover - guarded above
        raise RuntimeError("no loss term was produced")
    return LossBreakdown(total=total, kl=kl_term, ce=ce_term, retained_mass=retained)


def representation_loss(student_hidden: torch.Tensor, teacher_hidden: torch.Tensor) -> torch.Tensor:
    """Cosine-distance alignment of hidden states (Mode C)."""
    if student_hidden.shape != teacher_hidden.shape:
        raise ValueError("hidden states must have matching shapes")
    s = F.normalize(student_hidden.float(), dim=-1)
    t = F.normalize(teacher_hidden.float(), dim=-1)
    return (1.0 - (s * t).sum(dim=-1)).mean()
