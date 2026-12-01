"""Determinism and seed derivation (SPEC §6.14).

Seeds are derived by a counter-based function of ``(master, stream_name)`` so
that adding a new consumer of randomness never shifts an existing stream.
"""

from __future__ import annotations

import contextlib
import hashlib
import random
from collections.abc import Iterator

import numpy as np
import torch


def derive_seed(master: int, stream: str) -> int:
    """Deterministic 63-bit seed for a named stream."""
    digest = hashlib.blake2b(f"{master}:{stream}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch from one master seed."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover - gpu only
        torch.cuda.manual_seed_all(seed)


def make_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


@contextlib.contextmanager
def deterministic_mode(enabled: bool = True) -> Iterator[None]:
    """Enable reproducible algorithms and disable TF32 for the duration.

    Nondeterministic CUDA kernels force ``warn_only=False`` to raise instead of
    silently degrading: a reproducibility failure must be visible.
    """
    prev_tf32_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_threads = torch.get_num_threads()
    try:
        if enabled:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.use_deterministic_algorithms(True, warn_only=False)
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        torch.use_deterministic_algorithms(prev_det, warn_only=True)
        torch.set_num_threads(prev_threads)


def functional_seed_state() -> dict[str, int]:
    """Snapshot of the RNG state hashes, for resume equality checks."""
    torch_state = torch.random.get_rng_state()
    np_state = np.random.get_state()[1]
    return {
        "torch": int(hashlib.blake2b(torch_state.numpy().tobytes(), digest_size=8).hexdigest(), 16),
        "numpy": int(hashlib.blake2b(np_state.tobytes(), digest_size=8).hexdigest(), 16),
    }
