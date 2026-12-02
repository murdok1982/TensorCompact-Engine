"""Artifact metadata (generation/tokenizer) is preserved from the source (AC-106)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tensorcompact.serialization.loader import load_compressed_model
from tensorcompact.serialization.serializer import save_compressed_model


@pytest.mark.integration
def test_source_metadata_files_are_copied_and_reloadable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    generation = {"bos_token_id": 1, "eos_token_id": 2, "do_sample": False}
    tokenizer_config = {"tokenizer_class": "FakeTokenizer", "model_max_length": 128}
    (source / "generation_config.json").write_text(json.dumps(generation))
    (source / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))
    source_config = {"model_type": "synthetic", "hidden_size": 8, "_attn_implementation": "eager"}

    artifact = tmp_path / "artifact"
    model = torch.nn.Sequential(torch.nn.Linear(8, 8))
    save_compressed_model(
        model,
        artifact,
        model_architecture="synthetic",
        config=source_config,
        source_dir=source,
    )

    assert json.loads((artifact / "generation_config.json").read_text()) == generation
    assert json.loads((artifact / "tokenizer_config.json").read_text()) == tokenizer_config
    loaded = load_compressed_model(artifact)
    assert loaded.config == source_config
