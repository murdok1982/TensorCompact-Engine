"""Registered decomposition methods.

Importing this package registers every method exactly once; the registry is then
frozen so no later import can silently shadow an implementation.
"""

from __future__ import annotations

from typing import cast

from tensorcompact.math.decomposers.base import (
    Decomposer,
    DecompositionResult,
    decompose,
    decomposers,
    get,
    list_methods,
    register,
)
from tensorcompact.math.decomposers.iterative import (
    IterativeSVD,
    LowRankFactorization,
    iterative_svd,
    low_rank,
)
from tensorcompact.math.decomposers.svd_variants import (
    ExactSVD,
    RandomizedSVD,
    TruncatedSVD,
    exact_svd,
    randomized_svd,
    truncated_svd,
)
from tensorcompact.math.decomposers.tt_mpo import (
    ActivationAwareMPO,
    TTSVDDecomposer,
    activation_mpo_decomposer,
    tt_svd_decomposer,
)

for _name, _impl in (
    ("exact_svd", exact_svd),
    ("truncated_svd", truncated_svd),
    ("randomized_svd", randomized_svd),
    ("low_rank", low_rank),
    ("iterative_svd", iterative_svd),
    ("tt_svd", tt_svd_decomposer),
    ("activation_aware_mpo", activation_mpo_decomposer),
):
    if _name not in decomposers:
        decomposers.put(_name, cast("Decomposer", _impl))

__all__ = [
    "ActivationAwareMPO",
    "Decomposer",
    "DecompositionResult",
    "ExactSVD",
    "IterativeSVD",
    "LowRankFactorization",
    "RandomizedSVD",
    "TTSVDDecomposer",
    "TruncatedSVD",
    "activation_mpo_decomposer",
    "decompose",
    "decomposers",
    "exact_svd",
    "get",
    "iterative_svd",
    "list_methods",
    "low_rank",
    "randomized_svd",
    "register",
    "truncated_svd",
    "tt_svd_decomposer",
]
