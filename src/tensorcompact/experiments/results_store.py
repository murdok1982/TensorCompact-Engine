"""Append-only metric storage and run comparison (AC-153)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tensorcompact.core.io import atomic_write_json, read_json_strict


@dataclass
class Comparison:
    rows: list[dict[str, Any]]
    comparable: bool
    warnings: list[str]

    def to_table(self) -> str:
        if not self.rows:
            return "no runs to compare"
        header = f"{'run':<28} {'ppl':>10} {'delta':>10} {'params':>12} {'bytes':>12}"
        lines = [header, "-" * len(header)]
        for row in self.rows:
            delta = row.get("delta")
            delta_text = "n/a" if delta is None else f"{delta:+.4f}"
            lines.append(
                f"{row['run_id']:<28} {row.get('perplexity', float('nan')):>10.4f} "
                f"{delta_text:>10} {row.get('params', 0):>12,} {row.get('bytes', 0):>12,}"
            )
        if not self.comparable:
            lines.append("")
            lines.extend(self.warnings or ["runs are not directly comparable"])
        return "\n".join(lines)

    def to_json(self) -> dict[str, Any]:
        return {"rows": self.rows, "comparable": self.comparable, "warnings": self.warnings}


def append_metric(root: Path, run_id: str, name: str, value: float) -> None:
    path = root / run_id / "metrics.json"
    data: dict[str, Any] = {}
    if path.is_file():
        data = read_json_strict(path)
    data[name] = value
    atomic_write_json(path, data)


def load_runs(root: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not root.is_dir():
        return runs
    for directory in sorted(root.iterdir()):
        run_file = directory / "run.json"
        if not run_file.is_file():
            continue
        record = json.loads(run_file.read_text(encoding="utf-8"))
        metrics_file = directory / "metrics.json"
        record["metrics"] = (
            json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.is_file() else {}
        )
        env_file = directory / "environment.json"
        record["environment"] = (
            json.loads(env_file.read_text(encoding="utf-8")) if env_file.is_file() else {}
        )
        runs.append(record)
    return runs


def compare(
    root: Path,
    *,
    allow_cross_hardware: bool = False,
    metric: str = "perplexity",
) -> Comparison:
    runs = load_runs(root)
    warnings: list[str] = []
    fingerprints = {
        (run.get("environment", {}).get("machine"), run.get("environment", {}).get("device"))
        for run in runs
    }
    comparable = len(fingerprints) <= 1
    if not comparable and not allow_cross_hardware:
        warnings.append(
            "runs come from different hardware; results are not directly comparable "
            "(pass --allow-cross-hardware to proceed)"
        )
    rows = []
    for run in runs:
        metrics = run.get("metrics", {})
        rows.append(
            {
                "run_id": run["run_id"],
                metric: metrics.get(metric),
                "params": metrics.get("params", 0),
                "bytes": metrics.get("bytes", 0),
                "config_sha256": run.get("config_sha256", "")[:12],
            }
        )
    if not comparable and not allow_cross_hardware:
        rows = []
    if rows:
        baseline = rows[0].get(metric)
        for row in rows:
            value = row.get(metric)
            row["delta"] = (
                value - baseline
                if isinstance(value, (int, float)) and isinstance(baseline, (int, float))
                else None
            )
    return Comparison(rows=rows, comparable=comparable, warnings=warnings)
