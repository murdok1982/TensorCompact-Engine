# ADR-009 — "Rank-1 matrix" is not "TT-rank-1": correcting an acceptance criterion

- **Status:** Accepted (implementation phase, supersedes the Phase-0 wording of AC-035)
- **Date:** 2026-12-01
- **Deciders:** `@architect`, AGENT-02 (tensor mathematics), AGENT-09 (QA)
- **Related:** `SPEC.md §3 F-05 AC-035`, `docs/mathematical-foundations/tensor-conventions.md`

## Context

Phase 0 wrote, for `AC-035` (degenerate inputs):

> "…rank-1 matrices produce all-rank-1 cores."

While implementing `tt_svd` this turned out to be **false** for any order `d ≥ 2`.

Take `W = u vᵀ ∈ ℝ^{M×N}` and tensorise it into paired sites. The MPO tensor is

```
𝓦[i₁,j₁,i₂,j₂] = u[i₁,i₂] · v[j₁,j₂]
```

For this to have TT-rank 1 it would need to be a single product `a[i₁]·b[j₁]·c[i₂]·d[j₂]`, which requires
`u` to be separable across the `(m₁, m₂)` split — true only for very special `u`. A generic rank-1 *matrix*
is therefore **not** TT-rank-1. The correct statement involves **separable tensors**, not rank-1 matrices.

The failure was caught by the test suite: the original test asserted `all(r == 1)` for
`torch.outer(a, b)` and failed with plausible ranks of 2–4. Investigating the failure produced the
counterexample above.

## Decision

1. Correct `AC-035` to speak about **separable (Kronecker) tensors**, which genuinely have unit TT ranks.
2. Keep the other degenerate cases unchanged and still tested: zero matrix ⇒ finite all-zero cores with
   unit ranks; `NaN`/`Inf` ⇒ typed `NumericalError`.
3. Add `test_separable_tensor_has_unit_ranks` as the positive case, and keep a rank-1 *matrix* case only
   for the tolerance policy (which legitimately reduces it to rank 1 because the discarded singular
   values are numerically zero).

## Consequences

**Positive**

- The contract now states something true and testable.
- It documents a trap: an implementation that "optimises" rank-1 matrices by assuming unit TT rank
  would silently corrupt weights.
- The ADR process demonstrably caught a specification error before release, which is its purpose.

**Negative**

- One Phase-0 acceptance criterion was wrong. It is corrected here rather than quietly edited;
  `CONTRACT_VALIDATION.md` records the change.

## Verification

`tests/numerical/test_tt_svd.py::test_separable_tensor_has_unit_ranks` (exact, `1e-12`) and
`test_zero_matrix_and_non_finite` (degenerate handling).
