#!/usr/bin/env python3
"""Measure peak memory of one single-layer TT-SVD run in a fresh process.

Peak RSS is only comparable with the analytic estimator in a clean address
space: a second run inside the same interpreter reuses freed arenas and looks
artificially small (glibc keeps non-main arenas resident). This script is the
isolation boundary used by ``AC-018``/``AC-038``; it prints one JSON document
and never writes to the repository.

Usage:
    python scripts/measure_decompose_memory.py --metric rss --matrix 4096
    python scripts/measure_decompose_memory.py --metric tensor
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from tensorcompact.core.types import RankPolicy  # noqa: E402
from tensorcompact.hardware.memory_measurement import (  # noqa: E402
    measure_peak_rss,
    measure_tensor_peak,
)
from tensorcompact.math.shape_optimizer import optimize_tensorization  # noqa: E402
from tensorcompact.math.svd_decomposer import RankSpec, tt_svd  # noqa: E402


