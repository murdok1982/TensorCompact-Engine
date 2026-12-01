"""Structured logging with path redaction.

Two formats: ``text`` (human) and ``json`` (one object per line, for CI).
Log records never contain absolute home paths unless redaction is disabled.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from tensorcompact.security.redaction import redact

_LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}


class JsonFormatter(logging.Formatter):
    """One JSON object per line with the fields the CLI contract promises."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "event": record.getMessage(),
            "logger": record.name,
        }
        if hasattr(record, "run_id"):
            payload["run_id"] = record.run_id
        if hasattr(record, "extra_fields"):
            payload.update(record.extra_fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return redact(json.dumps(payload, ensure_ascii=False))


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        prefix = f"{record.levelname:<7}"
        return redact(f"{prefix} {record.getMessage()}")


def configure_logging(
    level: str = "INFO",
    fmt: str = "text",
    *,
    run_id: str | None = None,
    stream: Any = None,
) -> logging.Logger:
    """(Re)configure the root ``tensorcompact`` logger."""
    logger = logging.getLogger("tensorcompact")
    logger.setLevel(_LEVELS.get(level.upper(), 20))
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    if run_id:
        return logging.LoggerAdapter(logger, {"run_id": run_id})  # type: ignore[return-value]
    return logger


def log_event(logger: logging.Logger, event: str, **fields: Any) -> None:
    """Log ``event`` with structured fields attached."""
    logger.info(event, extra={"extra_fields": fields})


def warn_home_path(p: Path) -> str:
    """Render a path with the home directory collapsed to ``~``."""
    home = os.environ.get("HOME")
    if home and str(p).startswith(home):
        return "~" + str(p)[len(home) :]
    return str(p)
