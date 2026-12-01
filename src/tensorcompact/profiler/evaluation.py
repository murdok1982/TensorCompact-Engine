"""Perplexity / KL evaluation (SPEC §6.12)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from tensorcompact.math.metrics import kl_divergence, perplexity_from_nll


@dataclass
class EvaluationResult:
    perplexity: float
    nll: float
    n_tokens: int
    batches: int

    def to_json(self) -> dict[str, object]:
        return {
            "perplexity": self.perplexity,
            "nll": self.nll,
            "n_tokens": self.n_tokens,
            "batches": self.batches,
        }


@torch.no_grad()
def evaluate_perplexity(
    model: torch.nn.Module,
    batches: list[dict[str, torch.Tensor]],
    *,
    max_batches: int | None = None,
) -> EvaluationResult:
    """Token-weighted perplexity over whole sequences (no per-document averaging)."""
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    used = 0
    try:
        for batch in batches[: max_batches or len(batches)]:
            input_ids = batch["input_ids"]
            if input_ids.shape[1] < 2:
                continue
            out = model(input_ids=input_ids, labels=input_ids)
            n_tokens = int(input_ids.shape[1] - 1)
            total_nll += float(out.loss) * n_tokens
            total_tokens += n_tokens
            used += 1
    finally:
        model.train(was_training)
    if total_tokens == 0:
        return EvaluationResult(perplexity=float("nan"), nll=0.0, n_tokens=0, batches=0)
    return EvaluationResult(
        perplexity=perplexity_from_nll(total_nll, total_tokens),
        nll=total_nll,
        n_tokens=total_tokens,
        batches=used,
    )


@torch.no_grad()
def collect_logits(
    model: torch.nn.Module,
    batches: list[dict[str, torch.Tensor]],
    *,
    max_batches: int | None = None,
) -> list[torch.Tensor]:
    was_training = model.training
    model.eval()
    outs: list[torch.Tensor] = []
    try:
        for batch in batches[: max_batches or len(batches)]:
            outs.append(model(input_ids=batch["input_ids"]).logits.detach().cpu())
    finally:
        model.train(was_training)
    return outs


def softmax_entropy(logits: torch.Tensor) -> float:
    p = torch.softmax(logits.double(), dim=-1)
    return float(-(p * torch.log(p.clamp_min(1e-12))).sum(dim=-1).mean())


def kl_between(reference: list[torch.Tensor], candidate: list[torch.Tensor]) -> float:
    if not reference or not candidate:
        return 0.0
    values = [kl_divergence(r, c) for r, c in zip(reference, candidate, strict=False)]
    return sum(values) / len(values) if values else 0.0


def relative_delta(base: float, new: float) -> float:
    if not math.isfinite(base) or base == 0:
        return float("nan")
    return (new - base) / base
