# ADR-002 — Interleaved tensorisation requires an explicit copy

- **Status:** Accepted (Phase 0)
- **Date:** 2026-12-01
- **Deciders:** `@architect`, AGENT-02
- **Related:** `SPEC.md §6.1`, `docs/mathematical-foundations/tensor-conventions.md`

## Context

To build an MPO we need the tensor in paired-site order `(m_1,n_1,…,m_d,n_d)`. The obvious implementation is

```python
T = W.reshape(m1, n1, m2, n2, ...)   # tempting, wrong
```

This is **not** the same object as `W.reshape(m1,…,md,n1,…,nd).permute(...)`. The first reinterprets the flat buffer with a different index semantics and silently corrupts the weights (worked counterexample in `tensor-conventions.md §3.1`). The correct implementation is a reshape (view) followed by a permute, which **copies** the whole tensor.

## Decision

1. Tensorisation is always implemented as `reshape` → `permute`, never a direct reshape into interleaved shape.
2. The permute copy is treated as a first-class memory cost: it is included in `est_peak_bytes` and in the pre-flight assertion.
3. A dedicated round-trip test (`AC-022`) plus a storage-identity assertion (`test_permute_copies_not_views`) prevent regression.

## Consequences

**Positive**

- Correctness by construction, with a concrete regression test.
- Memory estimates are honest (up to 1× extra `M'N'` allocation).

**Negative**

- Peak memory during decomposition is higher than a naive estimate would suggest.
- For very large layers, the copy can be the difference between fitting and not fitting; this is why streaming per-layer is the default (`ADR-008`).

## Alternatives rejected

- **Direct interleaved reshape**: incorrect.
- **`as_strided` interleaved view**: possible in principle (permutation of a reshape is expressible with strides), but then every downstream kernel would need to handle non-contiguous tensors, likely costing far more than one copy and breaking `torch.linalg.svd` performance. Rejected for v1.0; may be revisited as an optimisation with measurements (`RQ-04`).

## Compliance

`AC-022`, `test_tensorize_roundtrip.py`, and the `est_peak_bytes` formula in `optimizer/cost_model.py`.
