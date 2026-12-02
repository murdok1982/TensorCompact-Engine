"""The compile backend matches eager or reports why it is unavailable (AC-072)."""

from __future__ import annotations

import pytest
import torch

from tensorcompact.core.types import RankPolicy
from tensorcompact.math.contraction_engine import CompileBackend, EagerBackend
from tensorcompact.math.mpo_linear import MPOLinear
from tensorcompact.math.tensorize import from_factors


@pytest.mark.slow
@pytest.mark.integration
def test_compile_backend_matches_eager_or_reports_unavailable() -> None:
    torch.manual_seed(0)
    shape = from_factors((4, 4), (4, 4), 16, 16)
    layer, _ = MPOLinear.from_weight(
        torch.randn(16, 16), shape, policy=RankPolicy.FIXED, max_rank=2
    )
    cores = [core.detach() for core in layer.cores]
    x = torch.randn(3, 16)

    compiled = CompileBackend()
    capability = compiled.capability()
    if not capability.available:
        assert capability.reason
        return
    got = compiled.contract(x, cores, shape)
    expected = EagerBackend().contract(x, cores, shape)
    assert torch.allclose(got, expected, atol=1e-5, rtol=1e-5)
