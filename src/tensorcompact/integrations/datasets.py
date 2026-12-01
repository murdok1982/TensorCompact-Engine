"""Local, offline-only dataset sources (SPEC §3 F-10, AC-085)."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tensorcompact.core.errors import DatasetUnavailableError, EmptyDatasetError
from tensorcompact.core.provenance import sha256_file


@dataclass(frozen=True)
class Sample:
    text: str
    source: str

    def __len__(self) -> int:
        return len(self.text)


@dataclass
class Dataset:
    samples: list[Sample]
    sha256: str
    path: str
    seed: int

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self) -> Iterator[Sample]:
        return iter(self.samples)

    def subset(self, n: int) -> Dataset:
        return Dataset(self.samples[:n], self.sha256, self.path, self.seed)


def load_dataset(
    path: Path,
    *,
    seed: int = 0,
    max_samples: int | None = None,
    min_chars: int = 1,
    shuffle: bool = True,
) -> Dataset:
    """Load JSONL (``{"text": ...}``) or plain text; deterministic ordering."""
    if not path.exists():
        raise DatasetUnavailableError(
            f"dataset not found: {path}",
            hint="Datasets must exist locally; nothing is downloaded automatically.",
        )
    samples: list[Sample] = []
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetUnavailableError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
                text = row.get("text") if isinstance(row, dict) else str(row)
                if text and len(text) >= min_chars:
                    samples.append(Sample(text=text, source=f"{path.name}:{lineno}"))
    else:
        text = path.read_text(encoding="utf-8")
        for idx, block in enumerate(text.split("\n\n")):
            block = block.strip()
            if len(block) >= min_chars:
                samples.append(Sample(text=block, source=f"{path.name}:{idx}"))

    if not samples:
        raise EmptyDatasetError(
            f"no usable samples in {path} (min_chars={min_chars})",
            hint="Check the file encoding and the --min-chars filter.",
        )

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(samples)
    if max_samples is not None:
        samples = samples[:max_samples]

    return Dataset(samples=samples, sha256=sha256_file(path), path=str(path), seed=seed)


def encode_dataset(
    dataset: Dataset,
    tokenizer: object,
    *,
    seq_len: int,
    max_samples: int | None = None,
) -> list[dict[str, list[int]]]:
    """Tokenise samples into fixed-length windows (ids only, no padding)."""
    samples = dataset.samples[:max_samples] if max_samples else dataset.samples
    out: list[dict[str, list[int]]] = []
    for sample in samples:
        callable_tokenizer: Any = tokenizer
        encoded = callable_tokenizer(
            sample.text, return_tensors=None, truncation=True, max_length=seq_len
        )
        ids = list(encoded["input_ids"])
        if len(ids) < 8:
            continue
        out.append({"input_ids": ids})
    if not out:
        raise EmptyDatasetError("tokenisation produced no usable windows")
    return out
