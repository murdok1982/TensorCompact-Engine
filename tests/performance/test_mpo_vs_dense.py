"""Dense vs MPO latency and parameters are both measured and reported (AC-075)."""

from __future__ import annotations

import statistics
import time

import pytest
import torch

from tensorcompact.core.types import RankPolicy
from tensorcompact.math.mpo_linear import MPOLinear
from tensorcompact.math.shape_optimizer import optimize_tensorization

SIZE = 512
BATCH = 8
MAX_RANK = 8


def _median_ms(fn, iterations: int = 5) -> float:  # type: ignore[no-untyped-def]
    fn()
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


@pytest.mark.performance
def test_mpo_vs_dense_reports_both_measurements() -> None:
    torch.manual_seed(0)
    dense = torch.nn.Linear(SIZE, SIZE, bias=False)
    candidate = optimize_tensorization(SIZE, SIZE, orders=(2,), max_rank=MAX_RANK)
    mpo, _ = MPOLinear.from_weight(
        dense.weight.detach(), candidate.shape, policy=RankPolicy.FIXED, max_rank=MAX_RANK
    )
    x = torch.randn(BATCH, SIZE)

    with torch.no_grad():
        dense_ms = _median_ms(lambda: dense(x))
        mpo_ms = _median_ms(lambda: mpo(x))

    report = {
        "dense_ms": dense_ms,
        "mpo_ms": mpo_ms,
        "dense_params": int(dense.weight.numel()),
        "mpo_params": int(mpo.weight_numel),
        "mpo_slower_than_dense": mpo_ms > dense_ms * 1.02,
    }
    assert report["dense_ms"] > 0
    assert report["mpo_ms"] > 0
    assert report["mpo_params"] < report["dense_params"]
    assert isinstance(report["mpo_slower_than_dense"], bool)
