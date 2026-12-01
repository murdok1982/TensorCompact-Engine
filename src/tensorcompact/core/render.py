"""Terminal design system (SPEC §4).

Tokens, status labels, tables and the three mandatory views (loading, empty,
error). Colour is never the only carrier of meaning and ``NO_COLOR`` is honoured.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

TOKENS = {
    "bg_canvas": "#0B0E14",
    "bg_surface": "#141922",
    "bg_elevated": "#1C2330",
    "border_subtle": "#2A3242",
    "border_strong": "#3D4759",
    "text_primary": "#E6EAF2",
    "text_secondary": "#A8B2C4",
    "text_muted": "#6E7A90",
    "accent": "#4C8DFF",
    "ok": "#3FB950",
    "warn": "#D29922",
    "danger": "#F85149",
    "blocked": "#A371F7",
}

STATUS_LABELS = {
    "ok": "[OK]",
    "warn": "[WARN]",
    "fail": "[FAIL]",
    "blocked": "[BLOCKED]",
    "skip": "[SKIP]",
}

RICH_STYLES = {
    "ok": "green",
    "warn": "yellow",
    "fail": "red",
    "blocked": "magenta",
    "skip": "dim",
    "accent": "blue",
}


def colour_enabled() -> bool:
    """``NO_COLOR`` wins; a non-TTY also disables colour."""
    if os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("FORCE_COLOR") is not None:
        return True
    return os.isatty(1)


@dataclass
class Table:
    columns: Sequence[str]
    rows: list[Sequence[str]]

    def render(self, width: int = 120) -> str:
        """Render as a table, or stack rows below 100 columns."""
        if width < 100:
            blocks = []
            for row in self.rows:
                pairs = [f"{name}: {value}" for name, value in zip(self.columns, row, strict=False)]
                blocks.append("\n".join(pairs))
            return "\n\n".join(blocks)
        widths = [len(name) for name in self.columns]
        for row in self.rows:
            for i, cell in enumerate(row):
                widths[i] = max(widths[i], len(str(cell)))
        header = "  ".join(name.ljust(widths[i]) for i, name in enumerate(self.columns))
        sep = "  ".join("-" * w for w in widths)
        body = "\n".join(
            "  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)) for row in self.rows
        )
        return "\n".join([header, sep, body]) if body else header


def status(label: str, message: str) -> str:
    key = label if label in STATUS_LABELS else "ok"
    return f"{STATUS_LABELS[key]} {message}"


def render_loading(phase: str, done: int, total: int, *, eta_seconds: float | None = None) -> str:
    pct = (100.0 * done / total) if total else 0.0
    filled = round(24 * (done / total)) if total else 0
    bar = "#" * filled + "-" * (24 - filled)
    eta = f" · eta {int(eta_seconds)}s" if eta_seconds is not None else ""
    return f"{phase} {done}/{total} [{bar}] {pct:.0f}%{eta}"


def render_empty(message: str, next_command: str) -> str:
    return f"{STATUS_LABELS['skip']} {message}\n    next: {next_command}"


def render_error(what: str, why: str, fix: str, exit_code: int) -> str:
    return f"{STATUS_LABELS['fail']} {what}\n    why: {why}\n    fix: {fix}\n    exit: {exit_code}"


def render_status_rows(items: Iterable[tuple[str, bool, str | None]]) -> str:
    lines = []
    for name, ok, reason in items:
        label = "ok" if ok else "blocked"
        suffix = f" ({reason})" if reason else ""
        lines.append(f"{STATUS_LABELS[label]} {name}{suffix}")
    return "\n".join(lines)


def heading(text: str) -> str:
    return f"{text}\n{'=' * len(text)}"


def kv_block(pairs: Iterable[tuple[str, object]]) -> str:
    rows = list(pairs)
    width = max((len(k) for k, _ in rows), default=0)
    return "\n".join(f"{k.ljust(width)}  {v}" for k, v in rows)


def token_report() -> dict[str, str]:
    return dict(TOKENS)
