"""Perplexity matches an independent hand-computed reference (AC-082)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorcompact.profiler.evaluation import evaluate_perplexity


class _TableModel(torch.nn.Module):
    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.table = torch.nn.Parameter(table, requires_grad=False)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):  # type: ignore[no-untyped-def]
        logits = self.table[input_ids]
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
            )
        return SimpleNamespace(logits=logits, loss=loss)


@pytest.mark.numerical
def test_perplexity_matches_hand_computed_reference() -> None:
    torch.manual_seed(0)
    vocab = 7
    table = torch.randn(vocab, vocab)
    model = _TableModel(table)
    input_ids = torch.tensor([[0, 1, 2, 3, 4]])
    result = evaluate_perplexity(model, [{"input_ids": input_ids}])

    log_probs = torch.log_softmax(table[input_ids][0, :-1].double(), dim=-1)
    targets = input_ids[0, 1:]
    nll = -log_probs[torch.arange(len(targets)), targets].sum()
    expected = math.exp(float(nll) / len(targets))
    assert result.perplexity == pytest.approx(expected, rel=1e-4)
    assert result.n_tokens == len(targets)
