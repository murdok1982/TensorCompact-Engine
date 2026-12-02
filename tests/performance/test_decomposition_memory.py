"""AC-038: peak allocation of a 4096^2 fp32 d=3 TT-SVD run is measured and bounded.

The bound is the documented one from ``SPEC.md §3 F-05``: ``8 * dense_bytes``.
Measurement runs in a fresh interpreter (see
``scripts/measure_decompose_memory.py``) so the number is a clean peak rather
than a delta polluted by arenas retained by earlier tests. The measured value
and the whole line-item sample are written to
``benchmarks/reports/phase1_decomposition_memory.json``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from tensorcompact.core.io import atomic_write_json

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "benchmarks" / "reports" / "phase1_decomposition_memory.json"
SCRIPT = REPO_ROOT / "scripts" / "measure_decompose_memory.py"

MATRIX = 4096
ORDER = 3
MAX_RANK = 32
ELEMENT_BYTES = 4
BOUND_FACTOR = 8


def _measure() -> dict[str, Any]:
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--metric",
            "tensor",
            "--matrix",
            str(MATRIX),
            "--order",
            str(ORDER),
            "--max-rank",
            str(MAX_RANK),
        ],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert completed.returncode == 0, (
        f"measurement helper failed ({completed.returncode}):\n{completed.stderr[-2000:]}"
    )
    return json.loads(completed.stdout)


