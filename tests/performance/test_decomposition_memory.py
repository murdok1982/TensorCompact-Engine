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


@pytest.mark.performance
def test_peak_allocation_within_documented_bound() -> None:
    """Measure peak live tensor bytes for ``4096x4096``, ``d=3`` TT-SVD."""
    payload = _measure()
    sample = payload["measurement"]
    dense_bytes = MATRIX * MATRIX * ELEMENT_BYTES
    bound_bytes = BOUND_FACTOR * dense_bytes
    peak_bytes = int(sample["peak_bytes"])
    passed = bool(sample["available"]) and peak_bytes <= bound_bytes

    report: dict[str, Any] = {
        "acceptance_criterion": "AC-038",
        "generated_at": datetime.now(UTC).isoformat(),
        "environment": payload["environment"],
        "matrix": {
            "shape": [MATRIX, MATRIX],
            "dtype": "float32",
            "element_bytes": ELEMENT_BYTES,
            "dense_bytes": dense_bytes,
        },
        "decomposition": {
            "method": "tt_svd",
            "order": ORDER,
            "max_rank": MAX_RANK,
            "shape": payload["shape"],
            **payload["decomposition"],
        },
        "bound": {
            "formula": f"{BOUND_FACTOR} * dense_bytes",
            "bytes": bound_bytes,
        },
        "measurement": sample,
        "ratio_to_dense": peak_bytes / dense_bytes if dense_bytes else 0.0,
        "passed": passed,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(REPORT_PATH, report)

    assert sample["available"], f"peak allocation could not be measured: {sample['reason']}"
    ranks = payload["decomposition"]["ranks"]
    assert len(ranks) == ORDER + 1
    assert ranks[0] == 1 and ranks[-1] == 1
    assert peak_bytes <= bound_bytes, (
        f"peak={peak_bytes} B exceeds the documented bound {bound_bytes} B "
        f"({peak_bytes / dense_bytes:.2f}x dense > {BOUND_FACTOR}x)"
    )
