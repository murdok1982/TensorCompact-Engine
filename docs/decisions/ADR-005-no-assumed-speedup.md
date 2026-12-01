# ADR-005 — MPO inference is not assumed faster than dense

- **Status:** Accepted (Phase 0)
- **Date:** 2026-12-01
- **Deciders:** `@architect`, AGENT-03, AGENT-08
- **Related:** `SPEC.md §6.9`, `SPEC.md §10`, `AC-075`, `AC-076`

## Context

"Fewer parameters ⇒ faster inference" is the most common false claim in compression literature. For an MPO layer with cores `(r_{k-1}, m_k, n_k, r_k)`, the contraction cost is

```
FLOPs ≈ 2B Σ_k (∏_{j≤k} m_j) · n_k · r_{k-1} · r_k
```

versus `2BMN` for dense. Depending on the rank/bond ratio, MPO can be **several times slower** than the dense matmul it replaces, even while using 60% fewer parameters. The gain is in storage and memory bandwidth, not necessarily compute.

## Decision

1. Ship a cost model that predicts FLOPs **and** peak temporary memory, and use it for backend/path selection.
2. Benchmarks must measure both representations with identical inputs, dtypes, warmup and iteration counts.
3. If MPO is slower, the report must set `mpo_slower_than_dense: true` and must not use acceleration language anywhere.
4. Marketing/documentation language is gated on a recorded benchmark (`AC-203`).

## Consequences

**Positive**

- Honesty is enforced mechanically, not culturally.
- The cost model enables sane planning (some layers should stay dense — which the optimiser already supports as `action: skip`).
- Users get actionable information: memory saved vs latency cost.

**Negative**

- Some users will be disappointed; that is preferable to a false claim.
- Requires benchmark infrastructure early (Phase 2, not Phase 7).

## Alternatives rejected

- **Optimise ranks with latency as the primary objective**: possible later (`RQ-04`), but requires a reliable cost model first; introducing it before measurement would be speculation.
- **Only report parameter reduction**: that is the specific dishonesty this ADR forbids.

## Compliance

`AC-075`, `AC-076`, `tests/performance/test_mpo_vs_dense.py`, `tests/unit/benchmarks/test_report_honesty.py`.
