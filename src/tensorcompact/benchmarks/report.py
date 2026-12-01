"""Report rendering facade (kept separate so renderers can be swapped)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from tensorcompact.benchmarks.harness import render_markdown, write_report
from tensorcompact.benchmarks.metrics import BenchmarkReport


class ReportRenderer(Protocol):
    fmt: str

    def render(self, report: BenchmarkReport) -> str: ...


class MarkdownRenderer:
    fmt = "markdown"

    def render(self, report: BenchmarkReport) -> str:
        return render_markdown(report)


class JsonRenderer:
    fmt = "json"

    def render(self, report: BenchmarkReport) -> str:
        import json

        return json.dumps(report.to_json(), indent=2, sort_keys=True)


RENDERERS: dict[str, ReportRenderer] = {"markdown": MarkdownRenderer(), "json": JsonRenderer()}


def render(report: BenchmarkReport, fmt: str = "markdown") -> str:
    return RENDERERS[fmt].render(report)


def write(report: BenchmarkReport, out: Path, fmt: str = "markdown") -> None:
    if fmt == "markdown":
        write_report(report, out)
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark_report.json").write_text(render(report, "json"), encoding="utf-8")


__all__ = ["RENDERERS", "JsonRenderer", "MarkdownRenderer", "ReportRenderer", "render", "write"]
