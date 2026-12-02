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


