"""Pareto frontier over evaluated candidates (AC-092)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    """A candidate plan in objective space (all objectives are *minimised*)."""

    key: str
    quality_cost: float
    memory_cost: float
    latency_cost: float
    params: int
    payload: dict[str, object] | None = None

    def objectives(self) -> tuple[float, float, float]:
        return (self.quality_cost, self.memory_cost, self.latency_cost)


def dominates(a: Point, b: Point) -> bool:
    """``a`` dominates ``b``: no worse on all objectives, strictly better on one."""
    av, bv = a.objectives(), b.objectives()
    return all(x <= y for x, y in zip(av, bv, strict=True)) and any(
        x < y for x, y in zip(av, bv, strict=True)
    )


def pareto_front(points: Sequence[Point]) -> list[Point]:
    """Return the non-dominated subset, deterministically ordered by key."""
    unique: dict[str, Point] = {}
    for point in points:
        unique[point.key] = point
    ordered = [unique[k] for k in sorted(unique)]
    front: list[Point] = []
    for candidate in ordered:
        if any(dominates(other, candidate) for other in ordered if other is not candidate):
            continue
        front.append(candidate)
    return front


def assert_non_dominated(front: Sequence[Point]) -> None:
    for i, a in enumerate(front):
        for j, b in enumerate(front):
            if i != j and dominates(a, b):
                raise AssertionError(f"point {a.key!r} dominates {b.key!r} inside the frontier")


def select(front: Sequence[Point], weights: tuple[float, float, float]) -> Point:
    """Weighted-sum selection over a normalised frontier."""
    if not front:
        raise ValueError("empty frontier")

    def normalise(values: list[float]) -> list[float]:
        lo, hi = min(values), max(values)
        span = hi - lo
        return [((v - lo) / span if span > 0 else 0.0) for v in values]

    q = normalise([p.quality_cost for p in front])
    m = normalise([p.memory_cost for p in front])
    t = normalise([p.latency_cost for p in front])
    scores = [weights[0] * q[i] + weights[1] * m[i] + weights[2] * t[i] for i in range(len(front))]
    best = min(range(len(front)), key=lambda i: (scores[i], front[i].key))
    return front[best]
