"""TT-SVD correctness, rank policies and error accounting (AC-030..AC-037).

Note on the order-2 case: for ``d=2`` the TT-SVD operates on the *site
matricisation* ``(p_1, p_2)``, which is a Kronecker reordering of ``W`` — not
``W`` itself. The correct invariant is therefore equality with the truncated SVD
of that reshaped matrix, which is what ``test_matches_site_matricised_svd`` checks.
"""

from __future__ import annotations

import pytest
import torch

from tensorcompact.core.errors import NumericalError
from tensorcompact.core.types import Canonical, RankPolicy
from tensorcompact.math.svd_decomposer import RankSpec, reconstruct_from_cores, tt_svd
from tensorcompact.math.tensorize import TensorShape, crop, from_factors, tensorize, untensorize


@pytest.mark.numerical
@pytest.mark.parametrize(("m", "n"), [(64, 64), (64, 32), (128, 64)])
def test_exact_reconstruction_without_truncation(m: int, n: int) -> None:
    torch.manual_seed(0)
    w = torch.randn(m, n, dtype=torch.float64)
    shape = from_factors((m // 8, 8), (n // 8, 8), m, n)
    spec = RankSpec(policy=RankPolicy.FIXED, max_rank=min(m, n))
    result = tt_svd(w, shape, spec, dtype=torch.float64)
    assert result.relative_error <= 1e-12
    recon = crop(reconstruct_from_cores(result.cores, shape), shape)
    assert torch.allclose(recon, w, atol=1e-10)


@pytest.mark.numerical
def test_matches_site_matricised_svd() -> None:
    """For d=2, TT-SVD equals truncated SVD of the site-matricised tensor."""
    torch.manual_seed(3)
    w = torch.randn(64, 48, dtype=torch.float64)
    shape = from_factors((8, 8), (8, 6), 64, 48)
    spec = RankSpec(policy=RankPolicy.FIXED, max_rank=4)
    result = tt_svd(w, shape, spec, dtype=torch.float64)

    flat = tensorize(w, shape).reshape(*shape.site_dims)
    u, s, vh = torch.linalg.svd(flat, full_matrices=False)
    best = (u[:, :4] * s[:4]) @ vh[:4]
    got = tensorize(crop(reconstruct_from_cores(result.cores, shape), shape), shape).reshape(
        *shape.site_dims
    )
    assert torch.allclose(got, best, atol=1e-9)


@pytest.mark.numerical
@pytest.mark.parametrize(
    ("m", "n", "of", "inf"),
    [
        (64, 64, (8, 8), (8, 8)),
        (64, 32, (4, 4, 4), (2, 4, 4)),
        (32, 32, (2, 2, 2, 4), (2, 2, 2, 4)),
    ],
)
def test_error_accounting_identity(
    m: int, n: int, of: tuple[int, ...], inf: tuple[int, ...]
) -> None:
    """||W - W_hat||^2 must equal sum_k eps_k^2 (SPEC §6.4, AC-032)."""
    torch.manual_seed(7)
    w = torch.randn(m, n, dtype=torch.float64)
    shape = from_factors(of, inf, m, n)
    result = tt_svd(w, shape, RankSpec(policy=RankPolicy.FIXED, max_rank=3), dtype=torch.float64)
    measured = result.relative_error**2
    accounted = sum(e * e for e in result.per_step_error) / float(torch.linalg.norm(w)) ** 2
    assert measured == pytest.approx(accounted, rel=1e-6, abs=1e-12)


@pytest.mark.numerical
def test_energy_policy_recovers_low_tt_rank() -> None:
    """A tensor with exact TT rank 4 must be captured at energy 0.99 with r <= 4."""
    torch.manual_seed(11)
    shape = from_factors((4, 4), (4, 4), 16, 16)
    tensor = torch.zeros(4, 4, 4, 4, dtype=torch.float64)
    for _ in range(4):
        a, b, c, d = (torch.randn(4, dtype=torch.float64) for _ in range(4))
        tensor += (
            a.view(-1, 1, 1, 1) * b.view(1, -1, 1, 1) * c.view(1, 1, -1, 1) * d.view(1, 1, 1, -1)
        )
    w = untensorize(tensor, shape)

    result = tt_svd(w, shape, RankSpec(policy=RankPolicy.ENERGY, energy=0.99, max_rank=8))
    for energy, rank in zip(result.per_step_energy, result.ranks[1:-1], strict=True):
        assert energy >= 0.99 - 1e-9 or rank == 8
    assert all(r <= 4 for r in result.ranks[1:-1])
    assert result.relative_error < 1e-6
    # At energy 1.0 the policy must keep at least the exact rank.
    full = tt_svd(w, shape, RankSpec(policy=RankPolicy.ENERGY, energy=1.0, max_rank=8))
    assert full.relative_error <= result.relative_error + 1e-12


@pytest.mark.numerical
def test_fixed_rank_respected() -> None:
    torch.manual_seed(12)
    w = torch.randn(96, 64)
    shape = from_factors((12, 8), (8, 8), 96, 64)
    result = tt_svd(w, shape, RankSpec(policy=RankPolicy.FIXED, max_rank=5))
    assert result.ranks[0] == 1 and result.ranks[-1] == 1
    assert all(r <= 5 for r in result.ranks[1:-1])


@pytest.mark.numerical
def test_zero_matrix_and_non_finite() -> None:
    shape = from_factors((4, 4), (4, 4), 16, 16)

    zeros = tt_svd(torch.zeros(16, 16), shape, RankSpec(policy=RankPolicy.FIXED, max_rank=4))
    recon = reconstruct_from_cores(zeros.cores, shape)
    assert torch.isfinite(recon).all()
    assert float(recon.abs().sum()) == 0.0
    assert all(r == 1 for r in zeros.ranks)

    bad = torch.zeros(16, 16)
    bad[3, 5] = float("nan")
    with pytest.raises(NumericalError):
        tt_svd(bad, shape)


@pytest.mark.numerical
def test_separable_tensor_has_unit_ranks() -> None:
    """A separable (Kronecker) tensor is the correct rank-1 case, not a rank-1 matrix.

    See ADR-009: ``W = u v^T`` is *not* generally TT-rank-1 once ``d >= 2``.
    """
    shape = from_factors((4, 4), (4, 4), 16, 16)
    a = torch.randn(4, dtype=torch.float64)
    b = torch.randn(4, dtype=torch.float64)
    c = torch.randn(4, dtype=torch.float64)
    d = torch.randn(4, dtype=torch.float64)
    tensor = a.view(-1, 1, 1, 1) * b.view(1, -1, 1, 1) * c.view(1, 1, -1, 1) * d.view(1, 1, 1, -1)
    w = untensorize(tensor, shape)

    result = tt_svd(
        w, shape, RankSpec(policy=RankPolicy.TOLERANCE, tolerance=1e-10), dtype=torch.float64
    )
    assert all(r == 1 for r in result.ranks)
    assert result.relative_error < 1e-12


@pytest.mark.numerical
@pytest.mark.parametrize("canonical", [Canonical.LEFT, Canonical.RIGHT, Canonical.BALANCED])
def test_canonical_forms_reconstruct_and_are_orthonormal(canonical: Canonical) -> None:
    torch.manual_seed(21)
    w = torch.randn(64, 64, dtype=torch.float64)
    shape = from_factors((8, 8), (8, 8), 64, 64)
    result = tt_svd(
        w,
        shape,
        RankSpec(policy=RankPolicy.FIXED, max_rank=64),
        canonical=canonical,
        dtype=torch.float64,
    )
    assert result.relative_error < 1e-12
    assert len(result.cores) == shape.order

    cores = result.cores
    if canonical is Canonical.LEFT:
        for core in cores[:-1]:
            flat = core.reshape(-1, core.shape[-1])
            gram = flat.mT @ flat
            assert torch.allclose(gram, torch.eye(gram.shape[0], dtype=gram.dtype), atol=1e-9)
    elif canonical is Canonical.RIGHT:
        for core in cores[1:]:
            flat = core.reshape(core.shape[0], -1)
            gram = flat @ flat.mT
            assert torch.allclose(gram, torch.eye(gram.shape[0], dtype=gram.dtype), atol=1e-9)


@pytest.mark.numerical
def test_determinism() -> None:
    torch.manual_seed(31)
    w = torch.randn(64, 64)
    shape = from_factors((8, 8), (8, 8), 64, 64)
    spec = RankSpec(policy=RankPolicy.FIXED, max_rank=4)
    a = tt_svd(w, shape, spec)
    b = tt_svd(w, shape, spec)
    for ca, cb in zip(a.cores, b.cores, strict=True):
        assert torch.equal(ca, cb)


@pytest.mark.numerical
def test_budget_policy_fits_parameter_budget() -> None:
    torch.manual_seed(41)
    w = torch.randn(128, 128)
    shape = from_factors((16, 8), (16, 8), 128, 128)
    budget = 4000
    result = tt_svd(w, shape, RankSpec(policy=RankPolicy.BUDGET, budget_params=budget, max_rank=16))
    assert result.params <= budget


@pytest.mark.numerical
def test_shape_mismatch_rejected() -> None:
    from tensorcompact.core.errors import InvalidMPOShapeError

    shape: TensorShape = from_factors((4, 4), (4, 4), 16, 16)
    with pytest.raises(InvalidMPOShapeError):
        tt_svd(torch.randn(8, 8), shape)
