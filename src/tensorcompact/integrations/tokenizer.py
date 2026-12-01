"""Tokenizer identity checks (SPEC §6.11).

Distillation across different vocabularies is refused: silent truncation would
turn a quality experiment into a numerical artefact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tensorcompact.core.errors import VocabularyMismatchError
from tensorcompact.core.provenance import sha256_json


def vocabulary_signature(tokenizer: Any) -> str:
    """Stable hash of the vocabulary, independent of file layout."""
    vocab = getattr(tokenizer, "get_vocab", None)
    if callable(vocab):
        mapping = vocab()
        return sha256_json({"size": len(mapping), "vocab": sorted(mapping.items())})
    size = getattr(tokenizer, "vocab_size", None)
    return sha256_json({"vocab_size": size})


def vocabulary_from_dir(model_dir: Path) -> str | None:
    for name in ("tokenizer.json", "vocab.json"):
        candidate = model_dir / name
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if name == "tokenizer.json":
                model = data.get("model", {})
                vocab = model.get("vocab") or {}
                if isinstance(vocab, dict) and vocab:
                    return sha256_json({"size": len(vocab), "vocab": sorted(vocab.items())})
            elif isinstance(data, dict):
                return sha256_json({"size": len(data), "vocab": sorted(data.items())})
    return None


def assert_compatible(teacher_sig: str | None, student_sig: str | None) -> None:
    """Raise when the two signatures are both known and differ."""
    if teacher_sig and student_sig and teacher_sig != student_sig:
        raise VocabularyMismatchError(
            "teacher and student tokenizers have different vocabularies",
            hint="Distillation requires a shared vocabulary; re-tokenise or pick a matching pair.",
            context={"teacher": teacher_sig[:16], "student": student_sig[:16]},
        )
