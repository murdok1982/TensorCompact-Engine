"""Path and credential redaction for logs and reports.

Kept in its own module so it can be imported by ``core.logging`` without a
circular dependency, and audited as a single choke point.
"""

from __future__ import annotations

import os
import re

_HOME = os.environ.get("HOME") or ""
_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"), r"\1<redacted>"),
    (
        re.compile(r"(?i)((?:api[_-]?key|token|password|secret)\s*[=:]\s*)['\"]?[^\s'\"]{6,}"),
        r"\1<redacted>",
    ),
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "<redacted-hf-token>"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "<redacted-gh-token>"),
    (re.compile(r"sk-[A-Za-z0-9]{20,}"), "<redacted-key>"),
]

if _HOME and len(_HOME) > 1:
    _PATTERNS.append((re.compile(re.escape(_HOME)), "~"))


def redact(text: str) -> str:
    """Remove credentials and collapse the home directory to ``~``."""
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def redact_path(path: str) -> str:
    return redact(str(path))
