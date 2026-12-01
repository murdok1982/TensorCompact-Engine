"""Contraction backends and path selection (AC-070, AC-071, AC-074)."""

from __future__ import annotations

import pytest
import torch

from tensorcompact.core.errors import BackendUnavailableError
from tensorcompact.core.types import Backend, RankPolicy
from tensorcompact.math.contraction_engine import (
    capabilities,
    contract,
    estimate_paths,
    resolve_backend,
    select_path,
)
from tensorcompact.math.mpo_linear import MPOLinear
from tensorcompact.math.tensorize import from_factors


def _cores(m: int, n: int, rank: int):  # type: ignore[no-untyped-def]
    torch.manual_seed(0)
    shape = from_factors((4, 4), (4, 4), 16, 16)
    layer, _ = MPOLinear.from_weight(
        torch.randn(m, n),
        shape,
        policy=RankPolicy.FIXED,
        max_rank=rank,
    )
    return [c.detach() for c in layer.cores], shape


@pytest.mark.numerical
def test_eager_matches_reference_contraction() -> None:
    cores, shape = _cores(16, 16, 4)
    x = torch.randn(5, 16)
    got = contract(x, cores, shape, backend=Backend.EAGER)

    # Independent reference: build the dense weight with einsum + untensorize.
    from tensorcompact.math.tensorize import crop, untensorize

    merged = torch.einsum("amnb,bpqc->mnpq", cores[0], cores[1])
    dense = crop(untensorize(merged.squeeze(0).squeeze(-1), shape), shape)
    reference = x @ dense.mT
    assert torch.allclose(got, reference, atol=1e-4)


@pytest.mark.unit
def test_unavailable_backend_raises_instead_of_falling_back() -> None:
    caps = capabilities()
    assert "eager" in caps and caps["eager"].available
    if caps["triton"].available:  # pragma: no cover - gpu only
        pytest.skip("triton is available on this host")
    with pytest.raises(BackendUnavailableError):
        resolve_backend(Backend.TRITON, strict=True)

    backend, cap = resolve_backend(Backend.TRITON, strict=False)
    assert backend.name == "eager"
    assert cap.reason is not None and "substituted_for" in cap.reason


@pytest.mark.unit
def test_capabilities_report_reasons() -> None:
    caps = capabilities()
    for name, cap in caps.items():
        assert cap.name == name
        if not cap.available:
            assert cap.reason, f"{name} must explain why it is unavailable"


@pytest.mark.numerical
def test_path_selection_respects_budget() -> None:
    cores, shape = _cores(16, 16, 4)
    ranks = (*(int(c.shape[0]) for c in cores), 1)
    paths = estimate_paths(shape, ranks, batch_tokens=1000, temp_budget_bytes=4096)
    chosen = select_path(paths)
    assert chosen.chunk_tokens <= 1000
    assert chosen.peak_bytes >= 0

    unbounded = estimate_paths(shape, ranks, batch_tokens=1000, temp_budget_bytes=None)
    assert unbounded[0].chunk_tokens == 1000


@pytest.mark.numerical
def test_chunked_execution_equals_unchunked() -> None:
    cores, shape = _cores(16, 16, 4)
    x = torch.randn(9, 16)
    full = contract(x, cores, shape, chunk_tokens=None)
    chunked = contract(x, cores, shape, chunk_tokens=2)
    assert torch.allclose(full, chunked, atol=1e-6)
