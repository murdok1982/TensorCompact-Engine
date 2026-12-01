# ADR-001 — Torch-only numerical substrate

- **Status:** Accepted (Phase 0)
- **Date:** 2026-12-01
- **Deciders:** `@architect` (AGENT-01), AGENT-02
- **Related:** `ARCHITECTURE.md §1`, `SPEC.md §6.13`

## Context

The framework decomposes weights (CPU or GPU), then *executes* compressed layers inside PyTorch models. Two candidate substrates existed:

1. NumPy/SciPy for linear algebra + Torch for execution.
2. Torch for everything.

Mixing substrates introduces a conversion boundary on every tensor: dtype mapping (`float32` vs `float32`), device transfer, autograd detachment, and endianness/contiguity assumptions. Every conversion is a potential silent bug, and large weight tensors would be copied twice per layer.

## Decision

Use `torch` as the single numerical substrate for all production paths. NumPy is permitted only for small analytical fixtures and reference checks; SciPy only in the `reference` extra for independent cross-validation.

## Consequences

**Positive**

- One dtype/device model across decomposition and inference.
- No conversion copies; peak memory is easier to reason about.
- Autograd flows through cores without a bridge.
- `torch.linalg.*` gives us `svd`, `cholesky`, `solve_triangular`, `eigh` with consistent semantics.

**Negative**

- Torch's SVD is less configurable than LAPACK directly (no driver selection exposed). Accepted: we do not need it.
- Torch CPU SVD can be slower than a tuned SciPy path for tall-skinny matrices. Measured in `TASK-P1-011`; if it matters, it is a performance issue, not a correctness one.
- We inherit Torch version coupling (`>=2.9,<3`).

## Alternatives rejected

- **NumPy hot path**: doubles memory and adds conversion bugs, for no correctness gain.
- **cuSOLVER / custom LAPACK bindings**: premature, platform-specific, and unnecessary for v1.0.

## Compliance

`mypy` + import-graph tests ensure `numpy`/`scipy` do not appear in hot modules (`math/svd_decomposer.py`, `math/mpo_linear.py`).
