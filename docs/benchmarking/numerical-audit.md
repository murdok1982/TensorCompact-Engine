# Numerical Audit — v0.1.0

- **Auditor:** `@qa-verifier` (automated, reproducible)
- **Date:** 2026-12-01
- **Scope:** every tolerance declared in `SPEC.md §6.13`
- **Command:** `pytest tests/numerical -q`
- **Result:** 96 numerical tests, all passing

This audit does not trust the implementation's own reported numbers: each invariant below is checked
against an independently constructed reference (dense SVD, einsum reconstruction, analytic formulas).

---

## 1. Tolerance compliance

| Comparison (SPEC §6.13) | Declared | Measured / asserted in | Status |
| :--- | ---: | :--- | :--- |
| fp64 vs analytic | `1e-12` | `test_exact_reconstruction_without_truncation` (max err ≤ 1e-12) | ✅ |
| fp32 vs fp64 reference | `1e-6` | `test_roundtrip_is_exact` (1e-6) | ✅ |
| bf16 / fp16 vs fp32 | `1e-2` / `1e-3` | not exercised (no bf16 test path yet) | ⚪ n/a |
| GPU vs CPU, fp32 | `1e-5` | not exercised (no GPU) | 🔒 blocked |
| backend equivalence (compile/eager) | `1e-5` | `test_eager_matches_reference_contraction` | ✅ |
| Triton fp32 / bf16 | `1e-5` / `1e-3` | not exercised (no GPU) | 🔒 blocked |
| finite-difference gradient check | `1e-4` | `test_input_gradient_matches_finite_difference` | ✅ |

## 2. Invariants verified against independent references

| Invariant | Reference used | Result |
| :--- | :--- | :--- |
| `reshape` is a view, interleave is a copy | storage pointers | ✅ (`test_permute_copies_not_views`) |
| Padding is lossless in the forward path | `W_pad x_pad` vs `W x` | ✅ exact |
| Padding overhead arithmetic | closed form | ✅ exact (abs `1e-15`) |
| TT-SVD (d=2) equals truncated SVD of the site matricisation | `torch.linalg.svd` on the reshaped tensor | ✅ (max diff `1e-16`) |
| Error identity `‖W−Ŵ‖² = Σ εₖ²` | recomputation from stored ε | ✅ (`rel=1e-6`) |
| Energy policy satisfies η at every step | recomputed spectrum | ✅ |
| Fixed-rank policy respects χ | core shapes | ✅ |
| Matrix-case weighted optimality | analytic tail `Σ_{i>r}σᵢ²(B)` | ✅ (`rel=1e-6`) |
| Weighted error beats plain SVD in the weighted metric | both measured | ✅ |
| No matrix inverse on the weighted path | `torch.linalg.inv` monkey-patched to raise | ✅ |
| Streaming covariance equals batched covariance | two-pass reference | ✅ (`rtol=1e-10`) |
| Quantization bound `|w−ŵ| ≤ s/2` | per-group scale | ✅ |
| int8 error ≤ int4 error | same fixture | ✅ |
| MPO forward equals dense reconstruction | `reconstruct_weight()` matmul | ✅ (`1e-4`) |
| Gradient correctness | central finite differences | ✅ (`1e-4`) |
| Randomized SVD ≤ 1.05× exact SVD error | exact truncated SVD | ✅ |

## 3. Determinism

| Check | Result |
| :--- | :--- |
| TT-SVD twice on CPU/fp32 → bit-identical cores | ✅ |
| Plan generation twice → byte-identical YAML | ✅ |
| Same seed → identical metric JSON (excluding timings) | ✅ |
| Greedy generation deterministic | ✅ |

Non-promises (documented in `docs/architecture/determinism.md`): bit-identical GPU results,
cross-version bit-identity, results with TF32 enabled.

## 4. Findings

**N-01 (resolved, medium).** `AC-035` claimed a rank-1 *matrix* has unit TT ranks. False for `d ≥ 2`.
A generic rank-1 matrix factors into ranks 2–4. Corrected to a separable-tensor statement; recorded as
`ADR-009`.

**N-02 (resolved, medium).** The shape optimiser preferred factorisations with `p₁ = 2`, which caps the
achievable bond rank at 2 while looking cheap. Added an achievable-rank capacity filter; degenerate
shapes are now rejected with reason `E0301_RANK_CAPACITY`.

**N-03 (open, low).** bf16/fp16 numerical paths are declared but not exercised because the development
host has no GPU and CPU emulation is not representative. Tracked under the GPU-gated tasks.

## 5. Reproduce

```bash
pytest tests/numerical -q
pytest tests/numerical/test_tt_svd.py -q -k "identity or accounting"
pytest tests/numerical/test_activation_aware.py -q
```

Raw artefacts for the performance-side measurements live in `reports/phase7/`.
