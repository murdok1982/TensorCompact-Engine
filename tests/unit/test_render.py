"""CLI render/design-system contract (SPEC §4)."""

from __future__ import annotations

import pytest

from tensorcompact.core.render import (
    STATUS_LABELS,
    TOKENS,
    Table,
    colour_enabled,
    render_empty,
    render_error,
    render_loading,
    render_status_rows,
    status,
)


@pytest.mark.unit
def test_design_tokens_are_complete() -> None:
    for key in (
        "bg_canvas",
        "text_primary",
        "accent",
        "ok",
        "warn",
        "danger",
        "blocked",
    ):
        assert key in TOKENS
        assert TOKENS[key].startswith("#")


@pytest.mark.unit
def test_status_is_never_colour_only() -> None:
    line = status("fail", "build failed")
    assert line.startswith("[FAIL]")
    assert all(label.startswith("[") for label in STATUS_LABELS.values())


@pytest.mark.unit
def test_no_color_is_honoured(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("NO_COLOR", "1")
    assert colour_enabled() is False
    monkeypatch.delenv("NO_COLOR")
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert colour_enabled() is True


@pytest.mark.unit
def test_loading_view_carries_counts_and_eta() -> None:
    line = render_loading("decompose", 7, 28, eta_seconds=192)
    assert "7/28" in line
    assert "%" in line
    assert "eta" in line


@pytest.mark.unit
def test_empty_view_names_the_next_command() -> None:
    line = render_empty("no runs found", "tensorcompact profile --model ./m")
    assert "tensorcompact profile" in line


@pytest.mark.unit
def test_error_view_has_fix_and_exit_code() -> None:
    line = render_error("load failed", "missing config.json", "pass --model", 2)
    assert "why:" in line and "fix:" in line and "exit: 2" in line


@pytest.mark.unit
def test_table_degrades_below_100_columns() -> None:
    table = Table(columns=["layer", "rank", "delta"], rows=[["a", "4", "0.01"]])
    wide = table.render(width=140)
    narrow = table.render(width=80)
    assert "layer" in wide and "rank" in wide
    assert "layer: a" in narrow
    assert "rank: 4" in narrow


@pytest.mark.unit
def test_status_rows_mark_blocked_items() -> None:
    text = render_status_rows([("cuda", False, "cuda_unavailable"), ("eager", True, None)])
    assert "[BLOCKED] cuda" in text
    assert "[OK] eager" in text
