"""Tensorisation search: enumerate, score and select MPO shapes (SPEC §3 F-04).

The optimiser never assumes "balanced factors are best". It enumerates valid
factorisations, computes exact arithmetic for padding and parameter counts, and
ranks candidates with a configurable cost function (``optimizer/cost_model``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

from tensorcompact.core.errors import NoFeasibleTensorizationError
from tensorcompact.math.tensorize import TensorShape, from_factors


@dataclass(frozen=True)
class CostModel:
    """Relative weights of the ranking objectives (all normalised to ~[0, 1])."""

    weight_params: float = 1.0
    weight_flops: float = 0.3
    weight_peak: float = 0.4
    weight_padding: float = 2.0
    weight_imbalance: float = 0.2
    weight_rank_capacity: float = 1.0
    batch_tokens: int = 1

    def score(self, candidate: Candidate, *, m: int, n: int, max_rank: int) -> float:
        dense_params = max(m * n, 1)
        dense_flops = max(2 * self.batch_tokens * m * n, 1)
        dense_peak = max(self.batch_tokens * m * 4, 1)
        imbalance = (
            max(candidate.shape.site_dims) / max(min(candidate.shape.site_dims), 1)
            if candidate.shape.site_dims
            else 1.0
        )
        # A shape whose first site is tiny can never exceed a small bond rank.
        # Rewarding its low parameter count would silently pick a representation
        # that cannot approximate the layer at all.
        capacity = max(1, min(achievable_rank(candidate.shape), max_rank))
        capacity_penalty = max(0.0, 1.0 - capacity / max(max_rank, 1))
        return (
            self.weight_params * (candidate.est_params / dense_params)
            + self.weight_flops * (candidate.est_flops / dense_flops)
            + self.weight_peak * (candidate.est_peak_bytes / dense_peak)
            + self.weight_padding * candidate.padding_overhead
            + self.weight_imbalance * math.log1p(imbalance) / 10.0
            + self.weight_rank_capacity * capacity_penalty
        )


@dataclass(frozen=True)
class Candidate:
    """One tensorisation option with its exact costs."""

    shape: TensorShape
    exact: bool
    alignment_ok: bool
    padding_overhead: float
    est_params: int
    est_flops: int
    est_peak_bytes: int
    ranks: tuple[int, ...]
    score: float = 0.0
    reject_reason: str | None = None

    @property
    def order(self) -> int:
        return self.shape.order

    @property
    def param_reduction(self) -> float:
        dense = self.shape.logical_out * self.shape.logical_in
        return 1.0 - self.est_params / dense if dense else 0.0

    def to_json(self) -> dict[str, object]:
        return {
            "order": self.order,
            "out_factors": list(self.shape.out_factors),
            "in_factors": list(self.shape.in_factors),
            "padded_out": self.shape.padded_out,
            "padded_in": self.shape.padded_in,
            "exact": self.exact,
            "alignment_ok": self.alignment_ok,
            "padding_overhead": self.padding_overhead,
            "est_params": self.est_params,
            "est_flops": self.est_flops,
            "est_peak_bytes": self.est_peak_bytes,
            "ranks": list(self.ranks),
            "score": self.score,
            "reject_reason": self.reject_reason,
        }


@dataclass
class SearchResult:
    """Selected candidate plus the full ordered list (for auditability)."""

    selected: Candidate
    ranked: list[Candidate] = field(default_factory=list)
    rejected: list[Candidate] = field(default_factory=list)

    def to_json(self) -> dict[str, object]:
        return {
            "selected": self.selected.to_json(),
            "ranked": [c.to_json() for c in self.ranked],
            "rejected": [c.to_json() for c in self.rejected],
        }


@lru_cache(maxsize=4096)
def _divisors(n: int) -> tuple[int, ...]:
    small: list[int] = []
    large: list[int] = []
    i = 2
    while i * i <= n:
        if n % i == 0:
            small.append(i)
            if i != n // i:
                large.append(n // i)
        i += 1
    return tuple(small + large[::-1])


@lru_cache(maxsize=4096)
def factorizations(n: int, d: int) -> tuple[tuple[int, ...], ...]:
    """All ordered factorisations of ``n`` into ``d`` factors, each ``>= 2``."""
    if d == 1:
        return ((n,),) if n >= 2 else ()
    out: list[tuple[int, ...]] = []
    for divisor in _divisors(n):
        rem = n // divisor
        if rem < 2 ** (d - 1):
            continue
        for tail in factorizations(rem, d - 1):
            out.append((divisor, *tail))
    # Deterministic order: prefer balanced factorisations first.
    out.sort(key=lambda t: (max(t) / min(t), t))
    return tuple(out)


def achievable_rank(shape: TensorShape) -> int:
    """Largest bond rank the factorisation can support (min over cut points)."""
    sites = shape.site_dims
    total = math.prod(sites)
    best = total
    cum = 1
    for k in range(shape.order - 1):
        cum *= sites[k]
        best = min(best, cum, total // cum)
    return max(1, best)


def _rank_heuristic(shape: TensorShape, max_rank: int) -> tuple[int, ...]:
    """Bond ranks realisable under a uniform cap, respecting boundary ranks."""
    sites = shape.site_dims
    total = math.prod(sites)
    ranks = [1]
    cum = 1
    for k in range(shape.order - 1):
        cum *= sites[k]
        ranks.append(max(1, min(max_rank, cum, total // cum)))
    ranks.append(1)
    return tuple(ranks)


def estimate_costs(
    shape: TensorShape,
    *,
    max_rank: int,
    batch_tokens: int = 1,
    bytes_per_element: int = 4,
) -> tuple[int, int, int, tuple[int, ...]]:
    """Return ``(params, flops, peak_bytes, ranks)`` using the SPEC §6.9 model."""
    ranks = _rank_heuristic(shape, max_rank)
    params = shape.params_for(ranks)
    flops = 0
    peak = 0
    prefix_m = 1
    for k in range(shape.order):
        prefix_m *= shape.out_factors[k]
        flops += 2 * batch_tokens * prefix_m * shape.in_factors[k] * ranks[k] * ranks[k + 1]
        peak = max(peak, batch_tokens * prefix_m * ranks[k + 1])
    return params, flops, peak * bytes_per_element, ranks


def _candidate(
    out_factors: tuple[int, ...],
    in_factors: tuple[int, ...],
    m: int,
    n: int,
    *,
    max_rank: int,
    alignment: int,
    batch_tokens: int,
    cost: CostModel,
) -> Candidate:
    shape = from_factors(out_factors, in_factors, m, n)
    params, flops, peak, ranks = estimate_costs(shape, max_rank=max_rank, batch_tokens=batch_tokens)
    alignment_ok = alignment <= 1 or all(p % alignment == 0 for p in shape.site_dims)
    candidate = Candidate(
        shape=shape,
        exact=shape.exact,
        alignment_ok=alignment_ok,
        padding_overhead=shape.padding_overhead,
        est_params=params,
        est_flops=flops,
        est_peak_bytes=peak,
        ranks=ranks,
    )
    scored = Candidate(
        shape=candidate.shape,
        exact=candidate.exact,
        alignment_ok=candidate.alignment_ok,
        padding_overhead=candidate.padding_overhead,
        est_params=candidate.est_params,
        est_flops=candidate.est_flops,
        est_peak_bytes=candidate.est_peak_bytes,
        ranks=candidate.ranks,
        score=cost.score(candidate, m=m, n=n, max_rank=max_rank),
    )
    return scored


def _padded_options(n: int, d: int, max_overhead: float) -> list[int]:
    """Smallest values ``>= n`` that factor into ``d`` parts, up to the overhead cap."""
    limit = max(n, math.ceil(n * (1.0 + max_overhead)) + 1)
    out: list[int] = []
    value = n
    while value <= limit and len(out) < 8:
        if factorizations(value, d):
            out.append(value)
        value += 1
    return out


def search(
    out_features: int,
    in_features: int,
    *,
    orders: tuple[int, ...] = (2, 3, 4),
    max_rank: int = 64,
    alignment: int = 1,
    max_padding_overhead: float = 0.05,
    batch_tokens: int = 1,
    cost: CostModel | None = None,
    max_candidates: int = 512,
    bytes_per_element: int = 4,
) -> SearchResult:
    """Enumerate and rank tensorisations; deterministic for identical inputs."""
    if out_features <= 0 or in_features <= 0:
        raise NoFeasibleTensorizationError(f"invalid dimensions ({out_features}, {in_features})")
    cost = cost or CostModel(batch_tokens=batch_tokens)
    ranked: list[Candidate] = []
    rejected: list[Candidate] = []

    for d in orders:
        exact_out = factorizations(out_features, d)
        exact_in = factorizations(in_features, d)
        combos: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        if exact_out and exact_in:
            for of in exact_out:
                for inf in exact_in:
                    combos.append((of, inf))
        else:
            out_opts = (
                [out_features]
                if exact_out
                else _padded_options(out_features, d, max_padding_overhead)
            )
            in_opts = (
                [in_features] if exact_in else _padded_options(in_features, d, max_padding_overhead)
            )
            for mo in out_opts:
                for ni in in_opts:
                    for of in factorizations(mo, d)[:4]:
                        for inf in factorizations(ni, d)[:4]:
                            combos.append((of, inf))

        for of, inf in combos[:max_candidates]:
            cand = _candidate(
                of,
                inf,
                out_features,
                in_features,
                max_rank=max_rank,
                alignment=alignment,
                batch_tokens=batch_tokens,
                cost=cost,
            )
            if cand.padding_overhead > max_padding_overhead + 1e-12:
                continue
            if not cand.alignment_ok:
                rejected.append(
                    Candidate(
                        shape=cand.shape,
                        exact=cand.exact,
                        alignment_ok=False,
                        padding_overhead=cand.padding_overhead,
                        est_params=cand.est_params,
                        est_flops=cand.est_flops,
                        est_peak_bytes=cand.est_peak_bytes,
                        ranks=cand.ranks,
                        score=cand.score,
                        reject_reason="E0301_ALIGNMENT",
                    )
                )
                continue
            ranked.append(cand)

    if not ranked:
        raise NoFeasibleTensorizationError(
            f"no feasible tensorisation for ({out_features}, {in_features}) "
            f"with orders={orders}, max_padding_overhead={max_padding_overhead}, "
            f"alignment={alignment}",
            context={
                "rejected": [
                    {
                        "order": c.order,
                        "factors": [c.shape.out_factors, c.shape.in_factors],
                        "overhead": c.padding_overhead,
                        "reason": c.reject_reason,
                    }
                    for c in rejected
                ]
            },
        )

    # Hard capacity filter: a factorisation whose cut points cannot express the
    # requested bond rank is not a cheaper option, it is a different (worse)
    # model. Keep only shapes that can actually hold min(max_rank, best_possible).
    if ranked:
        best_capacity = max(achievable_rank(c.shape) for c in ranked)
        threshold = min(max_rank, best_capacity)
        keep: list[Candidate] = []
        for cand in ranked:
            if achievable_rank(cand.shape) >= threshold:
                keep.append(cand)
            else:
                rejected.append(
                    Candidate(
                        shape=cand.shape,
                        exact=cand.exact,
                        alignment_ok=cand.alignment_ok,
                        padding_overhead=cand.padding_overhead,
                        est_params=cand.est_params,
                        est_flops=cand.est_flops,
                        est_peak_bytes=cand.est_peak_bytes,
                        ranks=cand.ranks,
                        score=cand.score,
                        reject_reason="E0301_RANK_CAPACITY",
                    )
                )
        ranked = keep

    ranked.sort(
        key=lambda c: (round(c.score, 12), c.order, c.shape.out_factors, c.shape.in_factors)
    )
    return SearchResult(selected=ranked[0], ranked=ranked, rejected=rejected)


def optimize_tensorization(
    out_features: int,
    in_features: int,
    **kwargs: object,
) -> Candidate:
    """Convenience wrapper returning only the selected candidate."""
    return search(out_features, in_features, **kwargs).selected  # type: ignore[arg-type]
