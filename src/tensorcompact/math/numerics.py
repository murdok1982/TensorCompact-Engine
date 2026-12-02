"""Numerical helpers: finiteness guards, dtype policy, stable factorisations.

Every linear-algebra call in the decomposition path goes through here so that
tolerances (``SPEC §6.13``) and failure modes have one implementation.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch

from tensorcompact.core.errors import FactorisationError, NumericalError

Tolerances: dict[str, float] = {
    "fp64_vs_analytic": 1e-12,
    "fp32_vs_fp64": 1e-6,
    "bf16_vs_fp32": 1e-2,
    "fp16_vs_fp32": 1e-3,
    "gpu_vs_cpu_fp32": 1e-5,
    "backend_equivalence_fp32": 1e-5,
    "triton_fp32": 1e-5,
    "triton_bf16": 1e-3,
    "gradcheck": 1e-4,
}

_DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def resolve_dtype(name: str) -> torch.dtype:
    try:
        return _DTYPES[name]
    except KeyError as exc:
        raise NumericalError(f"unsupported dtype '{name}'") from exc


def ensure_finite(t: torch.Tensor, *, name: str = "tensor") -> None:
    """Raise ``NumericalError`` naming the first non-finite mode index."""
    if torch.isfinite(t).all():
        return
    bad = (~torch.isfinite(t)).nonzero()
    idx = tuple(int(i) for i in bad[0].tolist())
    raise NumericalError(
        f"{name} contains non-finite values (NaN/Inf) at index {idx}",
        context={"name": name, "index": list(idx), "shape": list(t.shape)},
    )


def working_dtype(t: torch.Tensor) -> torch.dtype:
    """Promote low-precision storage to fp32 for factorisation."""
    if t.dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return t.dtype


def svd(
    matrix: torch.Tensor,
    *,
    compute_uv: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Economy SVD in an accumulation-safe dtype, with finiteness checking."""
    ensure_finite(matrix, name="svd input")
    work = matrix.to(working_dtype(matrix))
    try:
        u, s, vh = torch.linalg.svd(work, full_matrices=False)
    except torch.linalg.LinAlgError as exc:  # pragma: no cover - LAPACK failure
        raise NumericalError(f"SVD did not converge: {exc}") from exc
    if not torch.isfinite(s).all():  # pragma: no cover - defensive
        raise NumericalError("SVD produced non-finite singular values")
    return u, s, vh


def cholesky_or_eigh(
    matrix: torch.Tensor,
    *,
    regularization: float,
    max_condition: float = 1e8,
) -> tuple[torch.Tensor, torch.Tensor, str, float]:
    """Return ``(L, H_reg, method, condition)`` for a symmetric PSD matrix.

    Tries a Cholesky factorisation first; if the matrix is not positive definite
    (or is badly conditioned) it escalates regularisation and falls back to an
    eigenvalue floor, which always yields a valid factorisation.
    """
    ensure_finite(matrix, name="covariance")
    H = 0.5 * (matrix + matrix.mT)
    scale = float(torch.diagonal(H).mean()) if H.numel() else 1.0
    lam = regularization * max(scale, 1e-12)

    for _attempt in range(4):
        try:
            reg = H + lam * torch.eye(H.shape[0], dtype=H.dtype, device=H.device)
            L = torch.linalg.cholesky(reg)
            cond = _condition_estimate(reg)
            if cond <= max_condition:
                return L, reg, "cholesky", cond
            lam *= 100.0
        except torch.linalg.LinAlgError:
            lam *= 100.0
            continue

    # Eigenvalue floor: guaranteed to produce a positive-definite matrix.
    evals, evecs = torch.linalg.eigh(H)
    floor = max(float(evals.max()) * 1e-8, regularization)
    evals = torch.clamp(evals, min=floor)
    reg = (evecs * evals) @ evecs.mT
    L = torch.linalg.cholesky(reg + floor * torch.eye(H.shape[0], dtype=H.dtype, device=H.device))
    return L, reg, "eigh", _condition_estimate(reg)


def _condition_estimate(H: torch.Tensor) -> float:
    diag = torch.diagonal(H).abs()
    if not torch.isfinite(diag).all() or float(diag.min()) <= 0:
        return float("inf")
    return float(diag.max() / diag.min())


def unwhiten(B: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Return ``X`` such that ``X @ L == B`` (i.e. ``X = B @ L^{-1}``).

    A triangular solve is used; explicit inversion is forbidden (AC-055) because
    it squares the condition number.
    """
    ensure_finite(B, name="whitened weights")
    if B.shape[1] != L.shape[0]:
        raise FactorisationError(f"shape mismatch: B is {tuple(B.shape)}, L is {tuple(L.shape)}")
    rhs = B.mT.to(L.dtype).contiguous()
    solved = torch.linalg.solve_triangular(L.mT, rhs, upper=True)
    return solved.mT.to(B.dtype)


def whiten(W: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Return ``W @ L`` (the whitened weight)."""
    return W.to(L.dtype) @ L


_CHUNK_BYTES = 32 * 1024 * 1024


def _row_chunks(tensor: torch.Tensor) -> Iterator[torch.Tensor]:
    """Yield row blocks whose fp64 footprint stays near ``_CHUNK_BYTES``.

    Accumulating in fp64 while slicing keeps the error metric memory-bounded:
    a full fp64 copy of a 4096² fp32 matrix is 128 MiB, and the previous
    implementation materialised three of them (``AC-038``).
    """
    if tensor.dim() == 0 or tensor.numel() == 0:
        yield tensor
        return
    cols = max(int(tensor[0].numel()), 1)
    rows = max(_CHUNK_BYTES // (cols * 8), 1)
    for start in range(0, int(tensor.shape[0]), rows):
        yield tensor[start : start + rows]


def squared_frobenius(tensor: torch.Tensor) -> float:
    """``‖t‖²`` accumulated in float64 without a full float64 copy."""
    total = 0.0
    for block in _row_chunks(tensor):
        wide = block.to(torch.float64)
        total += float((wide * wide).sum())
    return total


def frobenius_norm(tensor: torch.Tensor) -> float:
    """Memory-bounded float64 Frobenius norm."""
    return math.sqrt(squared_frobenius(tensor))


def relative_frobenius_error(reference: torch.Tensor, approx: torch.Tensor) -> float:
    """``‖approx - reference‖ / ‖reference‖`` with float64 accumulation.

    Both operands are consumed in row chunks, so peak additional memory is a
    bounded multiple of the chunk size rather than of the whole tensor.
    """
    if reference.shape != approx.shape:
        raise FactorisationError(
            f"cannot compare tensors of shape {tuple(reference.shape)} and {tuple(approx.shape)}"
        )
    ref_sq = 0.0
    diff_sq = 0.0
    for ref_block, ap_block in zip(_row_chunks(reference), _row_chunks(approx), strict=True):
        wide_ref = ref_block.to(torch.float64)
        wide_ap = ap_block.to(torch.float64)
        ref_sq += float((wide_ref * wide_ref).sum())
        delta = wide_ap - wide_ref
        diff_sq += float((delta * delta).sum())
    if ref_sq == 0.0:
        return math.sqrt(diff_sq)
    return math.sqrt(diff_sq / ref_sq)
