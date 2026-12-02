"""Peak-memory measurement harness (AC-018, AC-038).

On a CPU host PyTorch exposes no ``max_memory_allocated`` counter, so a run is
measured with two independent, complementary instruments:

* **Tensor peak** — bytes of live PyTorch tensor storage, reconstructed from the
  profiler's allocator timeline. This is the closest analogue to
  ``torch.cuda.max_memory_allocated`` and is what ``AC-038`` bounds.
* **RSS delta** — growth of the process resident set sampled from a background
  thread. It includes allocator retention and native workspace, which is what
  ``AC-018`` compares against the analytic estimator.

Neither instrument infers a number: a metric that cannot be measured is
reported as ``available=False`` instead of being silently replaced by an
estimate.
"""

from __future__ import annotations

import ctypes
import gc
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import psutil

T = TypeVar("T")

DEFAULT_INTERVAL_S = 0.001


def release_free_memory() -> None:
    """Return freed heap pages to the OS before taking a baseline.

    glibc keeps freed arenas resident, which would otherwise make the next
    measured run inherit the previous one's high-water mark. The call is
    best-effort and a no-op on non-glibc platforms.
    """
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # pragma: no cover - musl/macOS
        return


@dataclass(frozen=True)
class TensorMemorySample:
    """Peak live tensor storage during a callable, in bytes."""

    peak_bytes: int
    final_bytes: int
    allocations: int
    method: str = "torch-profiler-allocations-v1"
    available: bool = True
    reason: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "peak_bytes": self.peak_bytes,
            "final_bytes": self.final_bytes,
            "allocations": self.allocations,
            "method": self.method,
            "available": self.available,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RssSample:
    """Resident-set growth sampled while a callable runs."""

    baseline_bytes: int
    peak_bytes: int
    final_bytes: int
    samples: int
    interval_s: float = DEFAULT_INTERVAL_S
    method: str = "rss-sampler-v1"

    @property
    def delta_bytes(self) -> int:
        """Peak growth above the pre-run baseline (never negative)."""
        return max(self.peak_bytes - self.baseline_bytes, 0)

    @property
    def final_delta_bytes(self) -> int:
        return max(self.final_bytes - self.baseline_bytes, 0)

    def to_json(self) -> dict[str, Any]:
        return {
            "baseline_bytes": self.baseline_bytes,
            "peak_bytes": self.peak_bytes,
            "final_bytes": self.final_bytes,
            "delta_bytes": self.delta_bytes,
            "final_delta_bytes": self.final_delta_bytes,
            "samples": self.samples,
            "interval_s": self.interval_s,
            "method": self.method,
        }


def _peak_from_timeline(events: Any) -> tuple[int, int, int]:
    """Fold allocator create/destroy events into ``(peak, final, count)``."""
    from torch.profiler._memory_profiler import Action

    ordered = sorted(
        (event for event in events if len(event) >= 4),
        key=lambda event: (event[0], 0 if event[1] is Action.DESTROY else 1),
    )
    live = 0
    peak = 0
    count = 0
    for _timestamp, action, _key, size in ordered:
        if action is Action.DESTROY:
            live -= int(size)
        else:
            live += int(size)
            count += 1
        peak = max(peak, live)
    return max(peak, 0), max(live, 0), count


def measure_tensor_peak(fn: Callable[[], T]) -> tuple[T, TensorMemorySample]:
    """Run ``fn`` and return ``(result, peak live tensor bytes)``.

    The profiler's memory timeline is private API. If the installed torch build
    does not expose it, the sample is returned as unavailable rather than
    guessed; callers must fail their bound check explicitly.
    """
    try:
        from torch.profiler import ProfilerActivity, profile
        from torch.profiler._memory_profiler import MemoryProfile
    except ImportError as exc:  # pragma: no cover - old torch without profiler memory
        result = fn()
        return result, TensorMemorySample(
            peak_bytes=0,
            final_bytes=0,
            allocations=0,
            available=False,
            reason=f"profiler_memory_unavailable:{type(exc).__name__}",
        )

    release_free_memory()
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        result = fn()
    try:
        profile_view = MemoryProfile(prof.profiler.kineto_results)
        peak, final, allocations = _peak_from_timeline(profile_view.timeline)
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:  # pragma: no cover
        return result, TensorMemorySample(
            peak_bytes=0,
            final_bytes=0,
            allocations=0,
            available=False,
            reason=f"profiler_timeline_failed:{type(exc).__name__}",
        )
    return result, TensorMemorySample(peak_bytes=peak, final_bytes=final, allocations=allocations)


class _RssSampler:
    def __init__(self, process: psutil.Process, interval_s: float) -> None:
        self.process = process
        self.interval_s = interval_s
        self.peak = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="rss-sampler", daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self.process.memory_info().rss)
            self.samples += 1
            time.sleep(self.interval_s)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)


def measure_peak_rss(
    fn: Callable[[], T],
    *,
    interval_s: float = DEFAULT_INTERVAL_S,
) -> tuple[T, RssSample]:
    """Run ``fn`` and sample process RSS from a background thread."""
    process = psutil.Process()
    release_free_memory()
    baseline = process.memory_info().rss
    sampler = _RssSampler(process, interval_s)
    sampler.peak = baseline
    sampler.start()
    try:
        result = fn()
    finally:
        sampler.stop()
    peak = max(sampler.peak, process.memory_info().rss)
    return result, RssSample(
        baseline_bytes=baseline,
        peak_bytes=peak,
        final_bytes=process.memory_info().rss,
        samples=sampler.samples,
        interval_s=interval_s,
    )


def relative_error(predicted: float, measured: float) -> float:
    """``|predicted - measured| / measured``; ``inf`` when measured is zero."""
    if measured == 0:
        return float("inf")
    return abs(predicted - measured) / measured


__all__ = [
    "DEFAULT_INTERVAL_S",
    "RssSample",
    "TensorMemorySample",
    "measure_peak_rss",
    "measure_tensor_peak",
    "relative_error",
    "release_free_memory",
]
