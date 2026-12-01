"""Cross-run trade-off analysis."""

from __future__ import annotations

from typing import Any

from tensorcompact.optimizer.pareto_optimizer import Point, pareto_front


def runs_to_points(runs: list[dict[str, Any]]) -> list[Point]:
    points: list[Point] = []
    for run in runs:
        metrics = run.get("metrics", {})
        if not metrics:
            continue
        points.append(
            Point(
                key=str(run.get("run_id")),
                quality_cost=float(metrics.get("perplexity", 0.0) or 0.0),
                memory_cost=float(metrics.get("bytes", 0) or 0),
                latency_cost=float(metrics.get("latency_ms", 0.0) or 0.0),
                params=int(metrics.get("params", 0) or 0),
                payload={"run_id": run.get("run_id")},
            )
        )
    return points


def best_tradeoffs(runs: list[dict[str, Any]]) -> list[str]:
    return [point.key for point in pareto_front(runs_to_points(runs))]


def summarise(runs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "runs": len(runs),
        "pareto": best_tradeoffs(runs),
    }
