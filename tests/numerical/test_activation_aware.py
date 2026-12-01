"""Activation-aware weighted decomposition (AC-050..AC-056).

The matrix-rank case is an exact theorem; the tensor-rank case is a labelled
heuristic whose regret is measured. These tests pin both statements down.
"""

from __future__ import annotations

import pytest
import torch

from tensorcompact.core.types import RankPolicy
from tensorcompact.math.activation_aware import activation_aware_mpo, weighted_error
from tensorcompact.math.numerics import cholesky_or_eigh, unwhiten
from tensorcompact.math.tensorize import crop, from_factors


def _covariance(n: int, seed: int = 0, ridge: float = 1e-3) -> torch.Tensor:
    torch.manual_seed(seed)
    a = torch.randn(n, n, dtype=torch.float64)
    return a @ a.mT / n + ridge * torch.eye(n, dtype=torch.float64)


@pytest.mark.numerical
def test_identity_covariance_degenerates_to_tt_svd() -> None:
    from tensorcompact.math.svd_decomposer import RankSpec, reconstruct_from_cores, tt_svd

    torch.manual_seed(0)
    weight = torch.randn(32, 32, dtype=torch.float64)
    shape = from_factors((4, 8), (4, 8), 32, 32)
    spec = RankSpec(policy=RankPolicy.FIXED, max_rank=4)

    plain = tt_svd(weight, shape, spec, dtype=torch.float64)
    plain_matrix = crop(reconstruct_from_cores(plain.cores, shape), shape)

    identity = torch.eye(32, dtype=torch.float64)
    aware = activation_aware_mpo(
        weight, identity, shape, spec, regularization=1e-12, variant="retensorize"
    )
    torch.testing.assert_close(
        torch.tensor(aware.relative_error), torch.tensor(plain.relative_error), rtol=1e-4, atol=1e-8
    )
    assert plain_matrix.shape == weight.shape


@pytest.mark.numerical
def test_matrix_case_is_weighted_optimal() -> None:
    """J(W_hat) must equal the analytic optimum of the weighted objective."""
    torch.manual_seed(1)
    m, n, r = 24, 32, 6
    weight = torch.randn(m, n, dtype=torch.float64)
    covariance = _covariance(n, seed=2)

    L, _reg, method, _cond = cholesky_or_eigh(covariance, regularization=1e-6)
    assert method in {"cholesky", "eigh"}
    B = weight @ L
    u, s, vh = torch.linalg.svd(B, full_matrices=False)
    best = (u[:, :r] * s[:r]) @ vh[:r]
    optimal = unwhiten(best, L)

    analytic_tail = float((s[r:] ** 2).sum() / (s**2).sum()) ** 0.5
    achieved = weighted_error(weight, optimal, L)
    assert achieved == pytest.approx(analytic_tail, rel=1e-6, abs=1e-9)

    # And it must beat the unweighted optimum measured in the weighted metric.
    up, sp, vhp = torch.linalg.svd(weight, full_matrices=False)
    plain = (up[:, :r] * sp[:r]) @ vhp[:r]
    plain_weighted = weighted_error(weight, plain, L)
    assert achieved <= plain_weighted + 1e-9


@pytest.mark.numerical
def test_weighted_error_reported_for_both_variants() -> None:
    torch.manual_seed(2)
    weight = torch.randn(32, 32, dtype=torch.float64)
    shape = from_factors((4, 8), (4, 8), 32, 32)
    covariance = _covariance(32, seed=3)
    from tensorcompact.math.svd_decomposer import RankSpec

    result = activation_aware_mpo(
        weight,
        covariance,
        shape,
        RankSpec(policy=RankPolicy.FIXED, max_rank=4),
        variant="retensorize",
    )
    assert result.weighted_relative_error is not None
    assert result.details["plain_weighted_error"] is not None
    assert result.details["matrix_optimal_weighted_error"] is not None
    assert result.weighted_error_regret is not None
    assert result.weighted_error_regret >= 0.0


@pytest.mark.numerical
def test_singular_covariance_falls_back_without_raising() -> None:
    torch.manual_seed(3)
    n = 16
    a = torch.randn(n, 3, dtype=torch.float64)
    singular = a @ a.mT  # rank 3, definitely not PD
    L, reg, method, cond = cholesky_or_eigh(singular, regularization=1e-3)
    assert method in {"cholesky", "eigh"}
    assert torch.isfinite(reg).all()
    # The regularised matrix must be genuinely positive definite.
    assert torch.linalg.eigvalsh(reg).min() > 0


@pytest.mark.unit
def test_no_matrix_inverse_on_the_weighted_path(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(4)
    weight = torch.randn(16, 16, dtype=torch.float64)
    shape = from_factors((4, 4), (4, 4), 16, 16)
    covariance = _covariance(16, seed=5)

    def forbidden(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("torch.linalg.inv must never be used")

    monkeypatch.setattr(torch.linalg, "inv", forbidden)
    result = activation_aware_mpo(weight, covariance, shape, variant="retensorize")
    assert result.cores


@pytest.mark.numerical
def test_covariance_estimator_matches_batch() -> None:
    from tensorcompact.math.covariance import CovarianceAccumulator, covariance_from_samples

    torch.manual_seed(6)
    samples = torch.randn(50, 12, dtype=torch.float64)
    accumulator = CovarianceAccumulator(12)
    for chunk in samples.split(7):
        accumulator.update(chunk)
    streamed = accumulator.finalize()
    batched = covariance_from_samples(samples)
    torch.testing.assert_close(streamed, batched, rtol=1e-10, atol=1e-12)
