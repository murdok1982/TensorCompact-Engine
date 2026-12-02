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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", choices=("rss", "tensor"), default="rss")
    parser.add_argument("--matrix", type=int, default=4096)
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--max-rank", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    candidate = optimize_tensorization(
        args.matrix, args.matrix, orders=(args.order,), max_rank=args.max_rank
    )
    shape = candidate.shape

    def run() -> dict[str, Any]:
        torch.manual_seed(args.seed)
        weight = torch.randn(args.matrix, args.matrix, dtype=torch.float32)
        result = tt_svd(weight, shape, RankSpec(policy=RankPolicy.FIXED, max_rank=args.max_rank))
        return {
            "ranks": list(result.ranks),
            "relative_error": result.relative_error,
            "params": result.params,
            "decomposition_elapsed_s": result.elapsed_s,
        }

    started = time.perf_counter()
    if args.metric == "tensor":
        summary, sample = measure_tensor_peak(run)
        measurement = {"metric": "tensor_peak", **sample.to_json()}
    else:
        summary, rss = measure_peak_rss(run)
        measurement = {"metric": "rss_delta", **rss.to_json()}
    elapsed = time.perf_counter() - started

    payload: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "device": "cpu",
        },
        "scenario": {
            "kind": "single_layer_tt_svd",
            "matrix": args.matrix,
            "order": args.order,
            "max_rank": args.max_rank,
            "seed": args.seed,
            "dtype": "float32",
        },
        "shape": {
            "out_factors": list(shape.out_factors),
            "in_factors": list(shape.in_factors),
            "padded_out": shape.padded_out,
            "padded_in": shape.padded_in,
            "exact": shape.exact,
        },
        "decomposition": summary,
        "measurement": measurement,
        "wall_elapsed_s": elapsed,
    }
    json.dump(payload, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0 if measurement.get("available", True) else 1


if __name__ == "__main__":
    sys.exit(main())
