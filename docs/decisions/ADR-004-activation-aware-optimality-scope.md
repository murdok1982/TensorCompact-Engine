# ADR-004 — Activation-aware whitening: exact for matrix ranks, heuristic for tensor ranks

- **Status:** Accepted (Phase 0)
- **Date:** 2026-12-01
- **Deciders:** `@architect`, AGENT-02
- **Related:** `SPEC.md §6.8`, `docs/mathematical-foundations/weighted-svd.md`

## Context

The objective `min_Ŵ Tr[(W-Ŵ)H(W-Ŵ)ᵀ]` with `H = LLᵀ` reduces to `min ‖B - ŴL‖_F²`, `B = WL`.

For matrix rank constraints this is **exactly** solved by truncated SVD of `B` followed by `B̂L⁻¹` (proof: `rank(ŴL) = rank(Ŵ)` for invertible `L`, so the feasible set maps onto itself).

For TT-rank constraints the feasible set is **not** preserved by right multiplication with `L⁻¹`. The commonly used "TT-SVD the whitened tensor, then unwhiten" pipeline is therefore a heuristic.

Published work (CompactifAI and much of the SVD-compression literature) is frequently ambiguous on this point. Building on an ambiguous claim would mean shipping an unprovable assertion.

## Decision

1. Implement the whitening pipeline with a **triangular solve** (never an inverse).
2. State exact optimality **only** for the matrix-rank case, and prove it in the docs.
3. For the tensor-rank case, label the method as a projection heuristic, and require:
   - measured weighted error on **held-out** samples for both plain and activation-aware variants (`AC-054`),
   - `weighted_error_regret` relative to the matrix-optimal solution (`AC-056`),
   - suppression of any optimality language when regret exceeds a configured threshold.
4. Offer two variants: `V-A` (retensorise) and `V-B` (absorb `L⁻¹` into the adjacent layer, exact for the fused pair, recorded as a fusion in the manifest).

## Consequences

**Positive**

- No false mathematical claims reach users or papers.
- The optimiser can *choose* plain vs. weighted based on measured numbers instead of doctrine.
- `V-B` gives a legitimate path to exactness where the graph permits it.

**Negative**

- More bookkeeping (regret, both errors, fusion metadata).
- The docs must carry a nuance many users will skip; mitigated by making the report show both numbers side by side.

## Compliance

`AC-050`–`AC-056`; `tests/numerical/test_activation_aware.py`; `tests/unit/math/test_no_matrix_inverse.py`.
