# ADR-003 — Error accounting is an identity, not an estimate

- **Status:** Accepted (Phase 0)
- **Date:** 2026-12-01
- **Deciders:** `@architect`, AGENT-02, AGENT-09
- **Related:** `SPEC.md §6.4`, `docs/mathematical-foundations/tt-svd-error-bounds.md`

## Context

TT-SVD truncates at `d-1` steps. Implementations commonly report a single "reconstruction error" at the end, and sometimes a theoretical bound. This makes it hard to know whether a numerical bug (e.g. a wrong residual update) is hiding inside an acceptable total error.

Theory gives something stronger than a bound: for the left-canonical construction, `‖𝓐 - 𝓐̃‖_F² = Σ_k ε_k²` **exactly** (`tt-svd-error-bounds.md §2`).

## Decision

1. Every decomposition records per-step discarded mass `ε_k²` and retained energy `η_k`.
2. The test suite asserts the identity `rel_error² ≈ Σ ε_k² / ‖𝓐‖²` (`AC-032`). A mismatch is a failed task, not a warning.
3. The theoretical bound (`ε‖𝓐‖_F` with `δ = ε‖𝓐‖/√(d-1)`) is reported *in addition*, clearly labelled as a bound.
4. Reports never call a fixed-rank result "optimal" — only "achieved" (`SPEC §6.4`).

## Consequences

**Positive**

- Bugs in the residual/absorb step surface immediately as accounting mismatches.
- Per-layer error attribution becomes possible in the plan and in `sensitivity_report.json`.
- Gives the optimiser a cheap, exact proxy for candidate comparison.

**Negative**

- Requires storing per-step diagnostics (negligible).
- Ties implementation structure to the left-canonical derivation; a right-canonical variant needs its own derivation, not a copy-paste.

## Compliance

`AC-032`, `AC-033`, `tests/numerical/test_tt_svd_error_accounting.py`.
