# ADR-007 — GPU backends are optional extras with capability probes

- **Status:** Accepted (Phase 0)
- **Date:** 2026-12-01
- **Deciders:** `@architect`, AGENT-03, AGENT-04
- **Related:** `ARCHITECTURE.md §10`, `SPEC.md §9.3`, `AC-071`, `AC-073`

## Context

The development host has no CUDA device. Requiring Triton or bitsandbytes at install time would make the package uninstallable or untestable there, and would couple correctness to hardware availability. Meanwhile, silently falling back from a requested GPU backend to CPU hides real failures and produces misleading benchmarks.

## Decision

1. Core dependencies are CPU-capable only. `triton` and `bitsandbytes` live in extras (`gpu`, `bnb`) and are imported **lazily**, inside capability-guarded functions.
2. Every backend exposes a `Capability {available, reason, version}` object produced by an actual probe (import + device check + smoke run).
3. Requesting an unavailable backend raises `BackendUnavailableError` when `strict=True`; when `strict=False` the substitution is recorded in the result object (`substituted_from`). Silent substitution is forbidden.
4. GPU-only acceptance criteria are marked `GATE: GPU` in `TASKS.md` and remain `[B]` on hosts without a device. CPU results are never presented as GPU validation.

## Consequences

**Positive**

- `pip install tensorcompact-engine` works everywhere; math and runtime remain testable on CPU.
- CI can run the full correctness suite without a GPU runner.
- Users get a precise reason when a backend is missing, instead of a mysterious slowdown.

**Negative**

- The Triton path is developed blind on this host: it can be written and gated, but not verified here. `AC-073` will stay blocked until a GPU runner exists. This is recorded, not hidden.
- Two code paths (eager + specialised) to keep equivalent; mitigated by mandatory equivalence tests before any timing.

## Compliance

`AC-071`, `AC-072`, `AC-073`, `tests/unit/math/test_backend_registry.py`, `tests/integration/test_triton_backend.py`.
