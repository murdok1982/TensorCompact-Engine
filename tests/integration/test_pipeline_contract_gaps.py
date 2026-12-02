"""Pipeline gaps: block offloading, atomic writes and trust_remote_code (AC-104/107/117)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tensorcompact.core.errors import MemoryBudgetExceededError, UnsupportedFormatError
from tensorcompact.integrations.transformers_adapter import load_local_model
from tensorcompact.serialization.serializer import save_compressed_model
from tensorcompact.surgeon.streaming import BlockOffloader, BlockScheduler


@pytest.mark.integration
def test_block_scheduler_processes_each_block_once_under_budget() -> None:
    """AC-104: 8 blocks, each visited exactly once, with a per-block budget."""
    torch.manual_seed(0)
    blocks: list[torch.nn.Module] = [torch.nn.Linear(8, 8) for _ in range(8)]
    largest = max(
        sum(int(p.numel() * p.element_size()) for p in block.parameters()) for block in blocks
    )
    seen: list[int] = []
    scheduler = BlockScheduler(blocks, budget_bytes=largest)
    for index, shape in scheduler.run(lambda block: block.weight.shape):
        seen.append(index)
        assert shape == torch.Size([8, 8])
    assert seen == list(range(8))

    with pytest.raises(MemoryBudgetExceededError):
        list(BlockScheduler(blocks, budget_bytes=1).run(lambda block: None))

    offloader = BlockOffloader(blocks, device="cpu")
    assert [index for index, _block in offloader] == list(range(8))
    assert offloader.peak_device_blocks() == 1


@pytest.mark.integration
def test_failed_artifact_write_leaves_no_partial_directory(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """AC-107: a crash mid-write leaves neither the target nor a staging dir."""
    model = torch.nn.Sequential(torch.nn.Linear(8, 8))
    target = tmp_path / "artifact"

    def boom(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("simulated crash")

    monkeypatch.setattr("tensorcompact.serialization.serializer.save_file", boom)
    with pytest.raises(RuntimeError):
        save_compressed_model(model, target)
    assert not target.exists()
    assert not list(tmp_path.glob("artifact.tmp-*"))


@pytest.mark.security
def test_trust_remote_code_is_never_allowed(tiny_saved_model) -> None:  # type: ignore[no-untyped-def]
    """AC-117: the flag is a hard boundary, not a configurable option."""
    with pytest.raises(UnsupportedFormatError):
        load_local_model(Path(tiny_saved_model), trust_remote_code=True)
