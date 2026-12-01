"""Offline-only quality evaluation (AC-161)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from tensorcompact.core.errors import DatasetUnavailableError
from tensorcompact.integrations.datasets import encode_dataset, load_dataset
from tensorcompact.profiler.evaluation import evaluate_perplexity


@dataclass
class QualityReport:
    dataset: str
    samples: int
    tokens: int
    perplexity: float

    def to_json(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "samples": self.samples,
            "tokens": self.tokens,
            "perplexity": self.perplexity,
        }


def evaluate_local(
    model: torch.nn.Module,
    tokenizer: Any,
    dataset_path: Path,
    *,
    seq_len: int = 128,
    max_samples: int = 16,
    offline: bool = True,
) -> QualityReport:
    """Evaluate on a local corpus. Nothing is downloaded, ever."""
    if offline and not dataset_path.exists():
        raise DatasetUnavailableError(
            f"dataset not found: {dataset_path}",
            hint="Provide a local JSONL/text file; offline mode never downloads data.",
        )
    dataset = load_dataset(dataset_path, max_samples=max_samples)
    batches = encode_dataset(dataset, tokenizer, seq_len=seq_len, max_samples=max_samples)
    tensors = [{"input_ids": torch.tensor([row["input_ids"]], dtype=torch.long)} for row in batches]
    result = evaluate_perplexity(model, tensors)
    return QualityReport(
        dataset=str(dataset_path),
        samples=len(tensors),
        tokens=result.n_tokens,
        perplexity=result.perplexity,
    )


def relative_perplexity_delta(before: float, after: float) -> float:
    if not math.isfinite(before) or before == 0:
        return float("nan")
    return (after - before) / before
