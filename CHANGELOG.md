# Changelog

All notable changes to TensorCompact-Engine are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versioning: [SemVer](https://semver.org/).

## [Unreleased] — 2026-12-02

Closes the three pending atomic tasks from the 0.1.0 backlog (82/84 verified; the remaining two are
GPU-gated and stay `[B] BLOCKED`).

### Added

- **Peak-memory measurement harness** (`hardware/memory_measurement.py`): tensor-allocation peak from
  the profiler timeline plus a background RSS sampler, both reporting `available=False` instead of
  guessing when the instrument is missing. `scripts/measure_decompose_memory.py` runs one measured
  TT-SVD scenario in a fresh process.
- **Recorded memory evidence**: `benchmarks/reports/phase1_decomposition_memory.json` (`AC-038`) and
  `benchmarks/reports/memory_prediction.json` (`AC-018`). `4096×4096`, `d=3`, fp32: peak tensor bytes
  4.02× dense against the documented 8× bound; predicted vs measured peak RSS differ by 9.81%
  (0.6–10% across runs, within the 25% tolerance).
- **Quantized artifact round-trip** (`AC-134`): `LayerRecord.kind="quantized"` and a `QuantRecord`
  carrying bits, scheme, group size, backend, fallback flag and SHA-256 digests of the scale and
  zero-point buffers. The loader revalidates all of them against the stored tensors.
- `tensorcompact quantize --out` now writes a loadable artifact (previously the option was accepted
  but ignored).

### Fixed

- **Decomposition peak memory**: the error-accounting path materialised three full fp64 copies of the
  weight, each sweep step copied the whole tensor to fp64 for its Frobenius norm, and `crop` copied
  exact-shape matrices. Peak allocation for `4096²` `d=3` dropped from 9.02× to 4.02× dense.
- Quantization tampering now fails closed: a mismatched bit width, group size, scheme, digest,
  backend or a missing record raises `ManifestSchemaError` naming the offending layer.

### Changed

- Test suite: 205 → 217 tests (2 performance, 10 integration for quantization).
- Strict mypy: 126 → 131 source files, still clean; `ruff format`/`ruff check` clean.
- Backlog: 79/84 → 82/84 verified.

### 2.0 Phase 0 — baseline repair (2026-12-02)

**Added**
- `tensorcompact serve --base-model` performs real greedy generation over HTTP (input token ids →
  output token ids) with body/token/`max_new_tokens` validation; the endpoint no longer returns a
  permanent `503`.
- `tests/integration/test_quantized_generation.py` measures `AC-136`: a quantized artifact generates
  and reports KL / top-1 agreement (no speed claim).
- Baseline audit (`audit/`), acceptance matrix, performance targets, research backlog and
  release-readiness verdict.
- `scripts/build_acceptance_matrix.py` with evidence-based statuses and safe `--fix-anchors`.

**Verification**
- Acceptance matrix re-anchored from audited maps: **141/144 ACs verified** (0 anchor gaps); 1 remains unannotated (docstring gate), 2 are GPU-blocked. Suite: **289 tests**.

**Security**
- `VULN-004` (HIGH): declared layer geometry is bound to the stored tensors and a
  `MAX_LAYER_ELEMENTS` cap is enforced before module construction.
- `VULN-005..008/010/012/013`: bias presence, finite scales, backend availability, layer names,
  JSON depth and symmetric-quantization input now fail closed.
- `VULN-016/017`: padding metadata is range/profiled and `serve` enforces JSON content type,
  loopback `Origin`/`Host`, prompt and concurrency limits, socket timeouts and authenticated health.
- Independent re-audit signed off **`APPROVED FOR RESEARCH USE`** (0 CRITICAL / 0 HIGH) at code
  `1f24b06`; `VULN-008` was reopened once for `dir(class)` vs `dir(instance)` and fixed.

**Fixed**
- Project URLs point at the real repository.
- `nn.Sequential` numeric layer names remain valid after adding the name validator.

## [0.1.0] — 2026-12-01 — Research preview

First implementation release. **Not validated on models larger than ~1B parameters** and **not
benchmarked on GPU hardware**; see the limitations section of the README.

### Added

**Tensor mathematics**
- Tensorisation with the exact C-order index convention, 2-D padding applied before reshaping, and an
  explicit note that the interleaving permute is a copy (ADR-002).
- Shape optimiser enumerating `d ∈ {2,3,4}` factorisations of `(M, N)`, with exact padding arithmetic,
  alignment constraints, an achievable-rank capacity filter, and a configurable cost model.
- Sequential TT-SVD with `fixed`, `energy`, `tolerance` and `budget` rank policies, three canonical
  absorption forms, and per-step error accounting that satisfies the identity `‖W−Ŵ‖² = Σ εₖ²`.
- Activation-aware weighted decomposition with Cholesky factorisation, eigenvalue fallback, and a
  triangular solve (never an explicit inverse), plus a measured `weighted_error_regret`.
- Decomposer registry: exact SVD, truncated SVD, randomized SVD, iterative SVD, low-rank factorization,
  TT-SVD and activation-aware MPO, all returning the same rich result object.

**Execution**
- `MPOLinear`: autograd-capable MPO layer whose forward pass never materialises the dense weight.
- Contraction engine with an eager reference backend, a smoke-gated `torch.compile` backend, and
  capability-gated Triton/CUDA backends that report `unavailable` with a reason instead of falling back.
- Memory-bounded chunked contraction with a cost model for FLOPs and peak temporary bytes.

**Compression pipeline**
- Hardware discovery and analytic memory estimation with a pre-flight refusal (`InsufficientResourcesError`).
- Activation collection with guaranteed hook cleanup and weight-immutability checks.
- Sensitivity profiling producing per-layer ΔPPL/KL curves over a rank grid, resumable via checkpoints.
- Deterministic multi-objective planner producing a hashed `compression_plan.yaml` with constraint
  validation and a Pareto frontier.
- Model surgeon with Llama/Qwen2/Mistral/Phi adapters (MHA, GQA and MQA), non-mutating replacement,
  streaming block processing and atomic artifact writes.

**Artifacts & runtime**
- Versioned manifest, SHA-256 integrity, artifact-root path jail, pickle refusal and
  `trust_remote_code=False`.
- Fail-closed loader with schema → version → paths → integrity → shapes validation order.
- Runtime that grafts MPO layers onto a base model, separates prefill/decode timing, accounts KV cache
  separately from weights, and generates token-for-token identically to Transformers (greedy).
- Loopback-only local serving with optional bearer token.

**Recovery & precision**
- SFT, full-distribution logit distillation, top-k distillation (labelled as an approximation) and
  representation alignment, with teacher cache invalidation and atomic resumable checkpoints.
- Group-wise affine int8/int4, NF4, policy enforcement that refuses to quantize MPO cores, and error
  measurement in both weight and activation space.

**Engineering**
- 144 acceptance criteria, 84 atomic tasks, executable cross-contract validation (33 checks).
- Structured logging (text/JSON), typed error taxonomy with stable exit codes, CLI design tokens with
  `NO_COLOR` support.
- 205 tests: unit, numerical, integration, performance and security.
- Forbidden-API scanner (AST-based, not regex), secret scanner, CI workflow with CPU matrix and a
  manual GPU job.

### Documented limitations in this release
- Triton/CUDA backends are declared and capability-gated but unverified (`AC-073`, `AC-017` blocked).
- GPU and large-model benchmarking is blocked on hardware.
- Per-symbol docstrings are partially missing (tracked in `pyproject.toml`).
- `quantize` supports the reference path only; no high-performance INT4 kernel ships yet.

### Changed
- `AC-035` corrected from "rank-1 matrix ⇒ unit TT ranks" to "separable tensor ⇒ unit TT ranks"
  (see `docs/decisions/ADR-009`).

### Fixed
- Shape optimiser no longer selects factorisations whose cut points cannot hold the requested bond
  rank (a degenerate `p₁ = 2` shape used to look cheap and be un-representable).
- `QuantizedTensor.dequantize` reshape bug for non-square weights.
- `RankSpec` now coerces string policies so identity comparisons are safe.
