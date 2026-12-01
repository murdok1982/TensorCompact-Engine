# ADR-008 — Streaming per-block processing is the default

- **Status:** Accepted (Phase 0)
- **Date:** 2026-12-01
- **Deciders:** `@architect`, AGENT-04
- **Related:** `docs/architecture/memory-model.md`, `AC-104`, `AC-013`

## Context

Model compression is memory-bound, not compute-bound. A 0.5B fp32 model is ~2 GiB of weights; decomposition adds padded copies, interleaved copies (ADR-002) and SVD workspace. Loading the whole model plus all workspaces is infeasible on consumer hardware, and the failure mode (OOM halfway through) wastes hours of work and can leave partial artifacts.

## Decision

1. The default compression path processes **one block at a time**, and **one layer at a time** within a block, freeing intermediates eagerly.
2. Peak memory is asserted **before** starting (`assert_resources_available`, `safety_factor ≥ 1.15`); refusal is a typed error with the binding resource and a remediation hint.
3. Artifacts are written atomically only after the last block succeeds; a crash leaves the previous state intact (`AC-107`).
4. Per-block checkpointing allows resume without reprocessing completed blocks.
5. Non-streaming (whole-model in memory) remains possible as an explicit opt-in for small models, and is measured, not assumed faster.

## Consequences

**Positive**

- Compression becomes possible on hardware that cannot hold the model.
- Failures are cheap: a refused pre-flight costs seconds, not hours.
- Resume is natural (block granularity).

**Negative**

- Repeated loading/offloading adds I/O overhead; the measured cost is reported.
- Some global statistics (e.g. a covariance over all layers) must be computed in a separate streaming pass rather than opportunistically.
- Block boundaries must be well-defined, which constrains adapter design (must expose block structure, not just flat modules).

## Compliance

`AC-104`, `AC-013`, `tests/integration/test_block_offloading.py`, `tests/integration/test_atomic_artifact_write.py`.
