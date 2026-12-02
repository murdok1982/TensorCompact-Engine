# IMPLEMENTATION INVENTORY

- **Commit:** `bfc0497` + Phase-0 working-tree repairs
- **Source size:** 86 modules (102 Python files including `__init__`), 10 811 LOC under `src/`
- **Tests:** 34 files, 289 tests (unit 67 · numerical 74 · integration 105 · security 39 · performance 4)
- **Docs:** 21 Markdown files, 9 ADRs
- **New contracts:** `ACCEPTANCE_MATRIX.md`, `PERFORMANCE_TARGETS.md`, `RESEARCH_BACKLOG.md`,
  `RELEASE_READINESS.md`, `audit/`

## Subsystem status

| Subsystem | Modules | Verification | Status |
| :--- | :--- | :--- | :--- |
| `core/` (config, errors, io, logging, provenance, registry, render, types, determinism) | 9 | 51 unit tests + integration | **Verified** |
| `math/` (tensorise, shape search, TT-SVD, activation-aware, decomposers, MPO, covariance, metrics, numerics) | 20 | 72 numerical tests, fp64 references, property identity | **Verified (CPU)** |
| `quantizer/` (affine/symmetric int8/int4, NF4, registry, policy, validation) | 6 | 9+ quantization tests, round-trip, tampering | **Reference path verified** — dequantizes before matmul; not a memory-saving kernel |
| `serialization/` (manifest, serializer, loader, integrity, migrations) | 5 | 28 security tests, quantized round-trip | **Verified** — fail-closed; geometry bound added in Phase 0 |
| `surgeon/` (registry, adapters, inspector, surgeon, offloader, streaming) | 7 | integration fixtures (Qwen2 tiny), synthetic plans | **Verified on tiny fixtures**; no real pretrained checkpoint |
| `profiler/` (hooks, activation collector, sensitivity, evaluation, report) | 5 | integration + unit | **Verified** |
| `optimizer/` (cost model, search, budget, Pareto, plan, policy) | 6 | deterministic plan tests | **Verified** |
| `healing/` (healer, distillation, teacher cache, scheduler, checkpoints, recovery) | 6 | integration healing tests | **Verified on tiny fixtures** |
| `hardware/` (detector, profile, capabilities, estimator, memory measurement) | 6 | unit + integration + performance | **Verified (CPU)**; GPU detection reports `cuda_unavailable` |
| `runtime/` (execution, generation, serving, cache, memory, scheduler, graph, kernels) | 9 | integration runtime + serving + quantized generation | **Verified (CPU)** — HTTP serving now performs real inference |
| `benchmarks/` (harness, metrics, quality, report, statistics) | 5 | unit benchmark contracts | **Verified**; only synthetic/random fixtures |
| `experiments/` (tracker, store, Pareto, reproducibility, config registry) | 5 | unit + integration | **Verified** |
| `security/` (offline guard, redaction, validators) | 4 | 28 security tests | **Verified**; new audit findings triaged |
| `integrations/` (transformers adapter, tokenizer, datasets) | 3 | tiny HF fixture | **Verified**; requires local files, `trust_remote_code=False` |
| `cli.py` | 1 | 15 commands, help/exit-code tests | **Verified**; `serve` repaired in Phase 0 |
| `kernels/`, `memory/`, `registry/`, `tensor_ring/`, `hierarchical_tucker/`, `fp8/`, `mxfp4/` | — | — | **Not implemented** — target architecture of 2.0; must not be exposed |

## Public interfaces

- **CLI:** `doctor, inspect, profile, plan, compress, heal, quantize, evaluate, bench, compare,
  resume, verify, serve, version, selftest` (15). `optimize, kernels, benchmark, export, migrate`
  are **not** exposed because they are not implemented.
- **Artifact format:** `tensorcompact-mpo` v1.0 — safetensors + manifest + config, SHA-256 integrity,
  padding/rank/precision/quantization metadata, provenance.
- **SDK:** `serialization.loader/serializer`, `runtime.execution_engine/generation_engine`,
  `optimizer.*`, `surgeon.*`, `quantizer.*`, `healing.*`.

## Test coverage map (by concern)

| Concern | Where |
| :--- | :--- |
| Numerical invariants (error identity, SVD equivalence, determinism) | `tests/numerical/` |
| Artifact security (traversal, pickle, tamper, decompression bomb) | `tests/security/` |
| End-to-end compression / runtime / CLI / serving / quantization | `tests/integration/` |
| Planner, config, registry, experiments | `tests/unit/` |
| Peak allocation and RSS prediction | `tests/performance/` |

## Honest gaps

1. No pretrained real-model evaluation (Tier 2/3 of the benchmark lab).
2. GPU/Triton paths implemented but not executed on CUDA.
3. Quantization is a correctness reference, not an optimized kernel.
4. Tensor Ring / Hierarchical Tucker / FP8 / MXFP4 are research items, not code.
5. 110 acceptance-criteria rows still need anchor re-pointing (`ACCEPTANCE_MATRIX.md`).
