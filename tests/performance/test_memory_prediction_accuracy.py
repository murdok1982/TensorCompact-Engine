"""AC-018: analytic peak-RSS prediction is compared with a measured decompose run.

The run is a single-layer ``4096x4096`` fp32 TT-SVD (``d=3``) measured in a
fresh interpreter, so ``total_params == eligible_params ==
largest_layer_params``. Predicted peak RSS comes from the shipped
:func:`estimate_resources` model; the pair is written to
``benchmarks/reports/memory_prediction.json``. The relative error must stay
within the documented ``≤ 25%``.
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
from tensorcompact.hardware.memory_estimator import estimate_resources
from tensorcompact.hardware.memory_measurement import relative_error

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "benchmarks" / "reports" / "memory_prediction.json"
SCRIPT = REPO_ROOT / "scripts" / "measure_decompose_memory.py"

MATRIX = 4096
ORDER = 3
MAX_RANK = 32
TOLERANCE = 0.25


def _measure() -> dict[str, Any]:
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--metric",
            "rss",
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


