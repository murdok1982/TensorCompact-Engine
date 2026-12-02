"""Structured JSON logging contract (AC-174)."""

from __future__ import annotations

import io
import json

import pytest

from tensorcompact.core.logging import configure_logging, log_event


@pytest.mark.unit
def test_json_logging_emits_one_object_per_line() -> None:
    stream = io.StringIO()
    logger = configure_logging("INFO", "json", stream=stream)
    log_event(logger, "test_event", key="value")
    payload = json.loads(stream.getvalue().strip())
    assert payload["event"] == "test_event"
    assert payload["level"] == "INFO"
    assert payload["key"] == "value"
    assert payload["ts"]
    assert payload["logger"] == "tensorcompact"
