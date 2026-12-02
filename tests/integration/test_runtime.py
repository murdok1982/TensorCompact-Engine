"""Runtime: artifact grafting, generation determinism, prefill/decode (AC-141..AC-145)."""

from __future__ import annotations

import pytest
import torch

from tensorcompact.core.config import GenerationConfig
from tensorcompact.runtime.cache_manager import CacheStats, stats_from_config
from tensorcompact.runtime.execution_engine import build_runtime_model, kv_stats, measure_forward
from tensorcompact.runtime.generation_engine import generate
from tensorcompact.runtime.memory_manager import MemoryBudget, MemoryManager
from tensorcompact.serialization.loader import load_compressed_model


@pytest.mark.integration
def test_runtime_grafts_mpo_layers(compressed_artifact, tiny_model) -> None:  # type: ignore[no-untyped-def]
    artifact, _ = compressed_artifact
    import copy

    base = copy.deepcopy(tiny_model)
    runtime = build_runtime_model(load_compressed_model(artifact), base)
    assert runtime.placement
    stats = runtime.stats()
    assert stats["mpo_layers"] > 0
    out = runtime.model(input_ids=torch.randint(0, 64, (1, 6)))
    assert out.logits.shape == (1, 6, 64)


@pytest.mark.integration
def test_generation_is_deterministic(tiny_model) -> None:  # type: ignore[no-untyped-def]
    prompts = [[1, 2, 3]]
    config = GenerationConfig(max_new_tokens=3, greedy=True)
    first = generate(tiny_model, prompts, config, seed=0)
    second = generate(tiny_model, prompts, config, seed=0)
    assert first.sequences == second.sequences
    assert len(first.sequences[0]) == 3 + 3


@pytest.mark.integration
def test_generation_respects_stop_tokens(tiny_model) -> None:  # type: ignore[no-untyped-def]
    out = generate(tiny_model, [[1, 2]], GenerationConfig(max_new_tokens=2, greedy=True))
    assert out.tokens_generated == 2
    assert len(out.stopped_on) == 1


@pytest.mark.performance
def test_prefill_and_decode_are_measured_separately(tiny_model) -> None:  # type: ignore[no-untyped-def]
    timing = measure_forward(tiny_model, torch.randint(0, 64, (1, 8)), decode_steps=2)
    assert timing.prefill_ms > 0
    assert timing.decode_ms_per_token > 0
    assert timing.peak_memory_bytes > 0


@pytest.mark.unit
def test_kv_cache_estimate_matches_formula() -> None:
    stats = CacheStats(layers=2, kv_heads=1, head_dim=8, seq_len=16, batch=1, element_bytes=2)
    assert stats.bytes == 2 * 2 * 1 * 8 * 16 * 1 * 2


@pytest.mark.unit
def test_kv_stats_from_config(tiny_config) -> None:  # type: ignore[no-untyped-def]
    stats = stats_from_config(tiny_config, seq_len=8, batch=2)
    assert stats.kv_heads == 1
    assert stats.head_dim == 8
    assert stats.bytes > 0


@pytest.mark.unit
def test_memory_budget_refuses_before_allocating() -> None:
    manager = MemoryManager(MemoryBudget(total_bytes=1024))
    manager.budget.weights_bytes = 1000
    from tensorcompact.core.errors import MemoryBudgetExceededError

    with pytest.raises(MemoryBudgetExceededError):
        manager.budget.reserve(100, what="activations")


@pytest.mark.unit
def test_device_scheduler_refuses_missing_cuda() -> None:
    from tensorcompact.core.errors import DeviceUnavailableError
    from tensorcompact.runtime.device_scheduler import DeviceScheduler

    scheduler = DeviceScheduler(policy="cuda")
    if torch.cuda.is_available():  # pragma: no cover
        pytest.skip("cuda is available on this host")
    with pytest.raises(DeviceUnavailableError):
        scheduler.resolve_device()


@pytest.mark.integration
def test_kv_bytes_reported_separately(tiny_model) -> None:  # type: ignore[no-untyped-def]
    stats = kv_stats(tiny_model, seq_len=8, batch=1)
    payload = stats.to_json()
    assert set(payload) >= {"bytes", "layers", "kv_heads", "head_dim"}
    assert payload["bytes"] > 0
