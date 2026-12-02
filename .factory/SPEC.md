# PROJECT SPECIFICATION (SINGLE SOURCE OF TRUTH)

- **Project Name:** TensorCompact-Engine
- **Status:** `DRAFT` (Phase 0 — contracts approved, no implementation yet)
- **Target Stack:** Python 3.11 / 3.12 · PyTorch 2.x (`>=2.9,<3`) · NumPy · Safetensors · Pydantic v2 · Typer · optional Triton / bitsandbytes / Transformers
- **Last Updated By:** `@architect` (Phase 0 baseline, 2026-12-01)
- **Companion contracts:** `.factory/ARCHITECTURE.md`, `.factory/TASKS.md`, `.factory/AGENTS.md`, `.factory/SECURITY_AUDIT.md`
- **Validation artifact:** `.factory/CONTRACT_VALIDATION.md`

> **Rule for `@qa-verifier`:** No `AC-XX` may be marked `[x]` without an executed automated test or verification command, with its output recorded as evidence. An AC that cannot be executed on the available hardware is marked `[B] BE BLOCKED`, never `[x]`.

> **Vocabulary discipline:** this project measures four *different* quantities and never conflates them:
> 1. **Parameter count reduction** (element count of the compressed representation),
> 2. **Serialized size reduction** (bytes on disk, after dtype/quantization),
> 3. **Runtime memory reduction** (peak RSS/VRAM during inference),
> 4. **Inference latency change** (wall-clock, may be *positive* i.e. slower).
> A claim of "70% compression" without naming the metric is a specification violation.

---

## 1. SCOPE & BOUNDARIES

### 1.1 In-Scope (Mandatory Deliverables)

- [x] **Sovereign local operation**: the framework runs fully offline after dependencies and artifacts are cached locally. No telemetry, no cloud, no implicit network access.
- [x] **Tensor mathematics engine**: tensorization/shape optimisation, TT-SVD/MPO decomposition, activation-aware weighted decomposition, alternative low-rank decomposers, and numerical reference tests.
- [x] **MPO inference primitive** (`MPOLinear`): autograd-capable `torch.nn.Module` whose forward pass never materialises the dense weight.
- [x] **Contraction engine**: eager reference backend, optional `torch.compile` backend, optional Triton backend, optional CUDA backend, with explicit capability detection and contraction-path selection.
- [x] **Hardware profiler and memory estimator**: capability discovery plus *pre-flight* memory/disk estimation for the whole compression pipeline.
- [x] **Sensitivity profiler**: activation collection, perplexity/KL sensitivity curves per eligible projection, resumable.
- [x] **Adaptive optimiser**: multi-objective budget allocation over a Pareto front, producing deterministic, reproducible `compression_plan.yaml`.
- [x] **Model surgeon**: architecture registry/adapters for Llama/Qwen2/Mistral/Phi-style decoder-only models, safe layer replacement, block offloading, streaming decomposition.
- [x] **Serialization**: safetensors + versioned JSON manifest + SHA-256 integrity verification + path/schema validation on load.
- [x] **Healing**: supervised fine-tuning, logit distillation (full and top-k), optional intermediate-representation distillation, teacher logit caching, checkpoint/resume.
- [x] **Hybrid quantization**: fp32/fp16/bf16/int8/int4/NF4 policies with group-wise scaling, capability checks and measured error.
- [x] **Inference runtime**: dense + MPO + mixed execution, prefill/decode separation, KV-cache accounting, batched generation.
- [x] **Experiment tracking and reproducible benchmarking**: run records, artifact hashes, Pareto analysis, `benchmark_report.md` + `benchmark_results.json`.
- [x] **Professional CLI**: `doctor, inspect, profile, plan, compress, heal, quantize, evaluate, bench, compare, resume, verify, serve`.
- [x] **Engineering baseline**: packaging, lint/type/test CI, ADRs, threat model, documentation.

### 1.2 Out-of-Scope (Explicit Exclusions)

- [ ] **Training foundation models from scratch.** This framework compresses and recovers existing checkpoints.
- [ ] **A hosted multi-tenant API / SaaS control plane.** `serve` is a *local* process bound to loopback by default.
- [ ] **Automatic model or dataset downloads.** Assets must exist locally; a download helper is a documented non-goal for v1.0.
- [ ] **Guaranteed compression ratios.** All ratio/quality numbers in `docs/benchmarking/` are *measured research targets*, never contractual guarantees.
- [ ] **Non-decoder architectures** (encoder-only, encoder-decoder, vision, MoE routing-aware compression). The adapter interface exists; support is not claimed until a test proves it.
- [ ] **Distributed multi-node compression.** Single-process, single-node only.
- [ ] **Fake acceleration.** No claim that MPO inference is faster than dense without a recorded benchmark showing it.
- [ ] **Pickle-based checkpoints for the compressed format.** Never produced, never loaded by default.
- [ ] **Windows/macOS as primary support targets.** Linux is the supported platform; other POSIX systems are best-effort and untested.

---

## 2. USER ROLES & ACCESS MATRIX

The product is a local CLI/SDK, so "roles" are **operator personas with distinct trust levels**, not HTTP sessions. The security-relevant distinction is *who supplied the artifact being loaded*.

| Role | Description | Trust Level | Allowed Resources / Actions |
| :--- | :--- | :--- | :--- |
| `researcher` | Runs experiments, inspects sensitivity, publishes benchmarks | Full local FS access under `--workdir` | `doctor, inspect, profile, plan, compress, heal, quantize, evaluate, bench, compare, resume, verify` |
| `operator` | Runs compression/inference from a reviewed plan | Full local FS, but only manifests that pass integrity checks | `inspect, compress, quantize, evaluate, verify, serve` (no `profile`/`heal` unless enabled) |
| `ci-runner` | Non-interactive automation | Least privilege; ephemeral `--workdir`; `--offline` mandatory | All commands with `--offline --log-format json --non-interactive`, no interactive prompts |
| `untrusted-artifact-author` | Supplies model directories, manifests, configs, datasets | **Untrusted input** | Cannot execute code. Every artifact is treated as hostile input and validated before use (`SECURITY_AUDIT.md §2`). |
| `maintainer` | Repository owner | Full repository + CI | Everything, plus `scripts/validate_contracts.py` and contract edits |

**Rules.**
- R1: No command may require network access. `--offline` is the default for `serve`, `evaluate`, `bench`, `heal`.
- R2: There is no authentication layer because there is no server; `serve` binds `127.0.0.1` and refuses `0.0.0.0` unless `--allow-remote` is passed *and* a shared token is configured. Failure to configure the token is a hard error, not a warning.
- R3: `trust_remote_code` is never `True`. A model requiring it fails closed with an actionable error (`AC-117`).

---

## 3. FUNCTIONAL REQUIREMENTS & ACCEPTANCE CRITERIA

Legend: `AC-XXX` is the verification anchor. Every AC names an executable test path under `tests/`. `[H]` = hardware-gated (requires CUDA); `[L]` = requires a locally available real model; `[P]` = performance measurement, not a pass/fail threshold.

---

### Feature F-01: Core Types, Configuration and Error Taxonomy
- **REQ-01:** The package exposes a stable core layer (`core/`) with: typed configuration models, a versioned error taxonomy, a deterministic serialisation helper, and logging primitives shared by every subsystem. Configuration is strictly validated: unknown keys are errors, not silently ignored.
  - [ ] **AC-001:** **Given** a valid config object, **when** it is serialised to YAML and parsed back, **then** the two objects compare equal and a second serialisation is byte-identical.
    - *Verification Test:* `tests/unit/test_config.py::test_yaml_roundtrip_is_byte_stable`
  - [ ] **AC-002:** **Given** a config containing an unknown key, **when** it is parsed, **then** a `ConfigValidationError` is raised whose message names the offending JSON pointer.
    - *Verification Test:* `tests/unit/test_config.py::test_unknown_key_rejected`
  - [ ] **AC-003:** **Given** any public entry point, **when** it fails, **then** the raised exception is a subclass of `TensorCompactError` carrying `code: str`, `hint: str` and no bare `Exception`/`RuntimeError` escapes.
    - *Verification Test:* `tests/unit/test_config.py::test_error_taxonomy_has_codes_and_exit_codes`
  - [ ] **AC-004:** **Given** any result object returned by the SDK, **when** it is passed to `to_json()`, **then** the output contains no tensors, no NaN/Inf, and validates against its declared schema.
    - *Verification Test:* `tests/unit/core/test_result_serialisation.py::test_decomposition_result_is_finite_and_schema_valid`

### Feature F-02: Hardware Discovery
- **REQ-02:** `hardware/` detects CPU model, physical/logical cores, total and *available* RAM, free disk on the target volume, GPU(s) with architecture and VRAM, CUDA/cuDNN versions, bf16/fp16 support, Triton and bitsandbytes availability. Capabilities that cannot be established are reported as `null` **with a reason**, never guessed.
  - [ ] **AC-010:** **Given** a CPU-only host, **when** `detect_hardware()` runs, **then** CPU fields are populated, GPU list is empty, and `gpu.reason == "cuda_unavailable"`.
    - *Verification Test:* `tests/integration/test_hardware_and_profiling.py::test_cpu_only_host_reports_reason`
  - [ ] **AC-011:** **Given** any host, **when** the profile is generated twice without hardware change, **then** the JSON is identical except for the `generated_at` field.
    - *Verification Test:* `tests/integration/test_hardware_and_profiling.py::test_profile_is_stable_and_schema_valid`
  - [ ] **AC-012:** **Given** a host where Triton import fails, **when** capabilities are probed, **then** `triton.available is False` and `triton.reason` contains the captured import error class name.
    - *Verification Test:* `tests/integration/test_hardware_and_profiling.py::test_triton_import_failure_reports_exception_class`
  - [ ] **AC-013:** **Given** a machine with less available memory than a plan requires, **when** the pre-flight check runs, **then** it raises `InsufficientResourcesError` naming the binding resource and the deficit, and no decomposition starts.
    - *Verification Test:* `tests/integration/test_hardware_and_profiling.py::test_preflight_refuses_insufficient_memory`
  - [ ] **AC-014:** **Given** the hardware profile, **when** it is written to `hardware_profile.json`, **then** it validates against `schemas/hardware_profile.schema.json`.
    - *Verification Test:* `tests/integration/test_hardware_and_profiling.py::test_profile_is_stable_and_schema_valid`

### Feature F-03: Memory and Disk Estimation
- **REQ-03:** `memory_estimator.py` reports, as separate line items: source weights, MPO cores, dense layers, optimizer states, gradients, activations, KV cache, teacher+student coexistence, temporary decomposition workspace, and artifact disk footprint. Estimators are analytic and are calibrated against measurements.
  - [ ] **AC-015:** **Given** a synthetic core list, **when** storage is estimated, **then** the estimate is within 1% of the measured `sum(t.numel()*t.element_size())`.
    - *Verification Test:* `tests/unit/test_memory_estimator_contract.py::test_core_storage_estimate_within_one_percent`
  - [ ] **AC-016:** **Given** a decomposition config, **when** peak temporary workspace is estimated, **then** the estimate is reported with the exact formula used and a `confidence` field, and is never `0`.
    - *Verification Test:* `tests/unit/test_memory_estimator_contract.py::test_temp_workspace_formula_and_confidence_are_reported`
  - [ ] **AC-017 [H]:** **Given** a CUDA device, **when** inference runs for a fixed prompt, **then** measured KV-cache bytes are within 5% of the analytic estimate (`2 · layers · kv_heads · head_dim · seq_len · batch · dtype_bytes`).
    - *Verification Test:* `tests/integration/hardware/test_kv_cache_estimate.py`
  - [ ] **AC-018 [P]:** **Given** a recorded decompose run, **when** predicted peak RSS is compared with measured peak RSS, **then** the relative error is ≤ 25% and the pair is stored in the report.
    - *Verification Test:* `tests/performance/test_memory_prediction_accuracy.py`

### Feature F-04: Tensor Shape Optimiser (Tensorization)
- **REQ-04:** `math/shape_optimizer.py` enumerates valid `d`-mode factorisations of `(M, N)` for `d ∈ {2,3,4}` (and mechanically for higher `d`), scores candidates with a configurable cost function, and returns exact or minimum-padding tensorisations with full metadata. No implicit "balanced is always best" assumption.
  - [ ] **AC-020:** **Given** `(M, N)` drawn from `{3072, 4096, 5120, 11008, 14336, 18944}²`, **when** candidates are enumerated for `d ∈ {2,3,4}`, **then** each returned candidate satisfies `∏m_k = M'` and `∏n_k = N'`, and `exact` is `True` iff `(M', N') == (M, N)`.
    - *Verification Test:* `tests/numerical/test_shape_optimizer.py::test_factorisations_are_exact_when_possible`
  - [ ] **AC-021:** **Given** a shape that cannot be factored exactly, **when** padding candidates are generated, **then** `padding_overhead == (M'*N')/(M*N) - 1` exactly and `(M', N')` are the smallest factorable dims above `(M, N)` under the configured alignment.
    - *Verification Test:* `tests/numerical/test_shape_optimizer.py::test_minimum_padding_is_arithmetically_exact`
  - [ ] **AC-022:** **Given** any returned tensorisation, **when** a random matrix is tensorized and fully reconstructed (no truncation), **then** `max|W - W_rec| ≤ 1e-6` (fp32) for `d ∈ {2,3,4}` and all supported shapes.
    - *Verification Test:* `tests/numerical/test_tensorize_roundtrip.py`
  - [ ] **AC-023:** **Given** a candidate, **when** costs are computed, **then** `param_count` equals the sum of the actual core shapes' element counts (recomputed by an independent helper), and `flops_estimate > 0`.
    - *Verification Test:* `tests/numerical/test_shape_optimizer.py::test_cost_model_matches_actual_cores`
  - [ ] **AC-024:** **Given** identical input and seed, **when** ranking runs twice, **then** the selected candidate and the full ordered candidate list are identical.
    - *Verification Test:* `tests/numerical/test_shape_optimizer.py::test_ranking_is_deterministic`
  - [ ] **AC-025:** **Given** `alignment=8`, **when** a candidate's physical dims are not multiples of 8, **then** the candidate is marked `alignment_ok=False`, penalised or rejected exactly per configuration, and the decision is recorded in `rejected[]` with a reason code.
    - *Verification Test:* `tests/numerical/test_shape_optimizer.py::test_alignment_rejection_is_recorded`
  - [ ] **AC-026:** **Given** a degenerate request (e.g. `d=4` on a prime-length dimension whose padding overhead exceeds the configured `max_padding_overhead`), **when** candidates are enumerated, **then** a typed `NoFeasibleTensorizationError` is raised listing the rejected candidates and their overheads.
    - *Verification Test:* `tests/numerical/test_shape_optimizer.py::test_infeasible_request_raises_with_context`

### Feature F-05: TT-SVD / MPO Decomposition
- **REQ-05:** `math/svd_decomposer.py` implements sequential TT-SVD over paired physical dimensions with configurable truncation (`fixed` rank χ, `energy` η, `tolerance` ε), canonical-form control (`left`, `right`, `balanced`), numerical safeguards (fp32 accumulation, optional fp64 reference, non-finite detection, zero-matrix handling, rank-one boundaries), and exact error accounting.
  - [ ] **AC-030:** **Given** a random matrix and no truncation, **when** decomposed and reconstructed, **then** relative Frobenius error `≤ 1e-6` (fp32) / `≤ 1e-12` (fp64) for `d ∈ {2,3,4}`.
    - *Verification Test:* `tests/numerical/test_tt_svd.py::test_exact_reconstruction_without_truncation`
  - [ ] **AC-031:** **Given** `d=2` and a target rank `r`, **when** TT-SVD runs, **then** the relative error matches the independent truncated-SVD reference within `1e-6`.
    - *Verification Test:* `tests/numerical/test_tt_svd.py::test_matches_dense_svd_d2`
  - [ ] **AC-032:** **Given** 50 randomised shapes/rank budgets (Hypothesis), **when** decomposition runs, **then** `rel_error² ≤ Σ_k ε_k²/‖W‖_F² + 1e-9`, i.e. the reported per-step errors are a true accounting of the total error.
    - *Verification Test:* `tests/numerical/test_tt_svd.py::test_error_accounting_identity`
  - [ ] **AC-033:** **Given** `policy="energy", eta=0.99`, **when** the decomposition returns, **then** the retained energy recomputed from the reference singular values is `≥ 0.99` at every step, and the achieved value is recorded.
    - *Verification Test:* `tests/numerical/test_tt_svd.py::test_energy_policy_is_satisfied`
  - [ ] **AC-034:** **Given** `policy="fixed", max_rank=chi`, **when** the decomposition returns, **then** every internal `r_k ≤ chi` and `r_0 == r_d == 1`.
    - *Verification Test:* `tests/numerical/test_tt_svd.py::test_fixed_rank_respected`
  - [ ] **AC-035:** **Given** pathological inputs (all-zero matrix, separable/Kronecker tensor, matrix containing `NaN`/`Inf`), **when** decomposed, **then** zeros produce finite all-zero cores, a **separable** tensor produces all bond ranks 1, and non-finite input raises `NumericalError` naming the mode index. (A rank-1 *matrix* is **not** TT-rank-1 for `d ≥ 2` — see `ADR-009`.)
    - *Verification Test:* `tests/numerical/test_tt_svd.py::test_degenerate_inputs`
  - [ ] **AC-036:** **Given** the three canonical policies, **when** each is applied to the same matrix, **then** all reconstruct within tolerance and a structural assertion shows singular values are absorbed into the expected core set.
    - *Verification Test:* `tests/numerical/test_tt_svd.py::test_canonical_forms`
  - [ ] **AC-037:** **Given** identical input and seed, **when** decomposition runs twice on CPU, **then** every core is bit-identical.
    - *Verification Test:* `tests/numerical/test_tt_svd.py::test_determinism`
  - [ ] **AC-038 [P]:** **Given** a `4096×4096` fp32 matrix, **when** `d=3` decomposition runs, **then** peak allocated bytes are recorded and are within the documented bound `8 × dense_bytes`; the measured value is written into the report.
    - *Verification Test:* `tests/performance/test_decomposition_memory.py`

### Feature F-06: Decomposition Registry and Alternatives
- **REQ-06:** `math/decomposers/` exposes one protocol (`Decomposer.fit(W, spec) -> DecompositionResult`) implemented by exact SVD, truncated SVD, randomised SVD, iterative/ALS refinement, generic matrix low-rank, TT-SVD, and activation-aware MPO. Every result reports dimensions, representation, ranks, errors, time, peak memory and precision.
  - [ ] **AC-040:** **Given** the registry, **when** every registered method is exercised on a fixture, **then** each returns a `DecompositionResult` with no required field left `None`.
    - *Verification Test:* `tests/unit/test_decomposers.py::test_every_method_populates_required_fields`
  - [ ] **AC-041:** **Given** an unknown method name, **when** requested, **then** `UnknownDecompositionError` lists the available names.
    - *Verification Test:* `tests/unit/test_decomposers.py::test_unknown_method_lists_alternatives`
  - [ ] **AC-042:** **Given** a spectrum-decaying matrix and target rank `r`, **when** randomised SVD (oversample 10, 2 power iterations) runs over 20 seeds, **then** its relative error is at most `1.05×` the exact truncated-SVD error in every run.
    - *Verification Test:* `tests/unit/test_decomposers.py::test_randomized_matches_exact_within_tolerance`
  - [ ] **AC-043:** **Given** an ALS-refined decomposition, **when** refinement runs, **then** the measured weighted objective is non-increasing within `1e-6` tolerance per sweep, and a non-improving sweep is reported as `refinement_rejected=True` rather than silently kept.
    - *Verification Test:* `tests/integration/test_mpo_contract_gaps.py::test_als_refinement_is_monotone_and_reports_rejection`

### Feature F-07: Activation-Aware Weighted Decomposition
- **REQ-07:** `math/activation_aware.py` estimates `H = E[xxᵀ] + λI` in a streaming fashion, factors `H = LLᵀ` (Cholesky, with eigenvalue fallback), decomposes `B = W L`, and recovers `Ŵ` by a **triangular solve**, not a matrix inverse. The implemented objective is `min Tr[(W-Ŵ)H(W-Ŵ)ᵀ]`. Achievement is measured on held-out samples; optimality claims are restricted to the matrix-rank case and are never extended to the tensor-rank case.
  - [ ] **AC-050:** **Given** `H = I` (identity covariance, λ=0), **when** activation-aware decomposition runs, **then** the result equals plain TT-SVD within `1e-6` relative.
    - *Verification Test:* `tests/numerical/test_activation_aware.py::test_identity_covariance_degenerates_to_tt_svd`
  - [ ] **AC-051:** **Given** a small full-rank `H` and a matrix rank budget `r`, **when** the matrix (non-tensor) path runs, **then** the achieved weighted error equals the analytic optimum obtained by eigendecomposition of `H` within `1e-5`, and is `≤` plain SVD's weighted error.
    - *Verification Test:* `tests/numerical/test_activation_aware.py::test_matrix_case_is_weighted_optimal`
  - [ ] **AC-052:** **Given** calibration activations, **when** covariance is estimated streaming vs batched, **then** the two covariances agree within `1e-6` relative on the same data.
    - *Verification Test:* `tests/numerical/test_activation_aware.py::test_covariance_estimator_matches_batch`
  - [ ] **AC-053:** **Given** a singular/near-singular covariance, **when** regularisation escalates and the eigendecomposition fallback triggers, **then** no `LinAlgError` escapes, and `result.factorisation == "eigh"` with the chosen λ is recorded.
    - *Verification Test:* `tests/numerical/test_activation_aware.py::test_singular_covariance_fallback`
  - [ ] **AC-054:** **Given** a calibrated layer, **when** both plain and activation-aware decompositions run, **then** `weighted_relative_error` is computed on held-out samples for **both** and both numbers appear in the result.
    - *Verification Test:* `tests/numerical/test_activation_aware.py::test_both_errors_reported`
  - [ ] **AC-055:** **Given** the activation-aware code path, **when** `torch.linalg.inv` is monkey-patched to raise, **then** the test still passes — proving a triangular solve is used.
    - *Verification Test:* `tests/numerical/test_activation_aware.py::test_no_matrix_inverse_on_the_weighted_path`
  - [ ] **AC-056:** **Given** the TT-rank-constrained path, **when** a result is produced, **then** `weighted_error_regret` (relative to the matrix-optimal weighted solution) is computed and stored; any user-facing claim of optimality is suppressed when `regret > config.optimality_claim_threshold`.
    - *Verification Test:* `tests/numerical/test_activation_aware.py::test_regret_is_reported`

### Feature F-08: `MPOLinear`
- **REQ-08:** `math/mpo_linear.py` implements `MPOLinear(torch.nn.Module)` with cores `G_k ∈ R^{r_{k-1}×m_k×n_k×r_k}`, `r_0 = r_d = 1`, optional bias, padding metadata, configurable backend, autograd support, arbitrary leading batch dimensions, and a forward pass that never reconstructs the dense weight.
  - [ ] **AC-060:** **Given** a compressed layer, **when** `forward(x)` and `reconstruct_weight() @ x` are compared, **then** the relative difference is `≤ 1e-5` for `d ∈ {2,3,4}` and leading dims `(N,)`, `(T,N)`, `(B,T,N)`.
    - *Verification Test:* `tests/unit/test_mpo_linear.py::test_forward_matches_dense_reconstruction`
  - [ ] **AC-061:** **Given** a `4096×4096` layer compressed to a small bond dimension, **when** `forward` runs, **then** the largest single tensor allocation observed is `< 0.25 × dense_weight_bytes`, and `reconstruct_weight` is asserted never called (spy).
    - *Verification Test:* `tests/performance/test_mpo_forward_never_materialises.py`
  - [ ] **AC-062:** **Given** fp64 inputs, **when** gradients w.r.t. input and every core are compared with central finite differences, **then** the relative error is `≤ 1e-4`.
    - *Verification Test:* `tests/numerical/test_mpo_gradients.py`
  - [ ] **AC-063:** **Given** a layer with bias and padding, **when** it is constructed and round-tripped through `state_dict`, **then** bias, `in_features`, `out_features`, `padded_in`, `padded_out` and tensorisation are all preserved.
    - *Verification Test:* `tests/integration/test_mpo_contract_gaps.py::test_state_dict_roundtrip_preserves_forward_and_metadata`
  - [ ] **AC-064:** **Given** an unsupported dtype combination (e.g. fp32 input, bf16 cores), **when** `forward` runs, **then** a typed `DtypeMismatchError` is raised instead of an implicit silent upcast.
    - *Verification Test:* `tests/unit/test_mpo_linear.py::test_dtype_mismatch_is_explicit`
  - [ ] **AC-065:** **Given** a layer saved and reloaded through safetensors, **when** the same input is forwarded, **then** the output is bit-identical on CPU/fp32.
    - *Verification Test:* `tests/integration/test_mpo_contract_gaps.py::test_artifact_roundtrip_preserves_mpo_forward`
  - [ ] **AC-066:** **Given** inputs of shape `(N,)` and `(0, N)`, **when** forwarded, **then** outputs are `(M,)` and `(0, M)` with no error and no NaN.
    - *Verification Test:* `tests/unit/test_mpo_linear.py::test_empty_batch_and_single_vector`
  - [ ] **AC-067:** **Given** inconsistent core shapes, **when** the module is constructed, **then** `InvalidMPOShapeError` names the offending core index and the mismatched dimension.
    - *Verification Test:* `tests/unit/test_mpo_linear.py::test_bad_core_named`

### Feature F-09: Contraction Engine and Backends
- **REQ-09:** `math/contraction_engine.py` and `runtime/contraction_engine.py` provide a backend registry (`eager`, `compile`, `triton`, `cuda`) with capability detection, contraction-path selection (FLOPs **and** peak temporary memory **and** layout), and honest failure reporting. Requesting an unavailable backend is an error, never a silent CPU fallback.
  - [ ] **AC-070:** **Given** 100 randomised configurations, **when** the eager backend contracts, **then** results match the reference einsum implementation within `1e-6`.
    - *Verification Test:* `tests/numerical/test_contraction_paths.py`
  - [ ] **AC-071:** **Given** an unavailable backend, **when** it is requested with `strict=True`, **then** `BackendUnavailableError` is raised with the detection reason; with `strict=False` the engine reports which backend was substituted **in the result object**.
    - *Verification Test:* `tests/numerical/test_contraction_paths.py::test_unavailable_backend_raises_instead_of_falling_back`
  - [ ] **AC-072:** **Given** the `compile` backend available, **when** outputs are compared with eager, **then** they agree within `1e-5`, or the backend reports `unavailable` with a reason.
    - *Verification Test:* `tests/integration/test_compile_backend_equivalence.py::test_compile_backend_matches_eager_or_reports_unavailable`
  - [ ] **AC-073 [H]:** **Given** a CUDA device with Triton, **when** the Triton path runs for fp32/bf16, **then** outputs match eager within `1e-5`/`1e-3`; on CPU the backend must report `unavailable` and the suite must skip with recorded evidence.
    - *Verification Test:* `tests/integration/test_triton_backend.py`
  - [ ] **AC-074 [P]:** **Given** ≥10 configurations, **when** the selected path is compared with measured peak temporary memory, **then** the selection never picks a path whose measured peak exceeds the estimated peak by more than 30%, and the estimate/measurement pairs are stored.
    - *Verification Test:* `tests/numerical/test_contraction_paths.py::test_path_selection_respects_budget`
  - [ ] **AC-075 [P]:** **Given** MPO and dense layers with identical inputs, **when** benchmarked with warmup and ≥5 iterations, **then** latency median/p90/std, peak memory and parameter count are reported for both in schema-validated JSON.
    - *Verification Test:* `tests/performance/test_mpo_vs_dense.py::test_mpo_vs_dense_reports_both_measurements`
  - [ ] **AC-076:** **Given** a benchmark where MPO is slower, **when** the report is generated, **then** the report contains `"mpo_slower_than_dense": true` and no text claims acceleration.
    - *Verification Test:* `tests/unit/test_benchmarks.py::test_mpo_slower_flag_and_no_acceleration_claim`

### Feature F-10: Activation Collection and Sensitivity Profiling
- **REQ-10:** `profiler/` hooks eligible projections only, restores the model exactly, measures baseline perplexity, per-layer ΔPPL and KL across a rank grid, and emits a schema-validated `sensitivity_report.json` that is resumable.
  - [ ] **AC-080:** **Given** a model, **when** collection finishes, **then** module count, dtypes, `requires_grad` flags and hook count equal the pre-run state, and weights hash identically.
    - *Verification Test:* `tests/integration/test_hardware_and_profiling.py::test_activation_collector_restores_model`
  - [ ] **AC-081:** **Given** fixture configs for Llama (MHA), Qwen2 (GQA) and Mistral/Phi (GQA/MHA variants), **when** the architecture adapter runs, **then** exactly the expected `q,k,v,o,gate,up,down` projections are identified, including `kv_heads < heads` and `kv_heads == 1`.
    - *Verification Test:* `tests/integration/test_pipeline_synthetic.py::test_inspect_finds_every_projection`
  - [ ] **AC-082:** **Given** a fixed tiny model and token stream, **when** the evaluator computes perplexity, **then** it matches an independent reference implementation within `1e-4`.
    - *Verification Test:* `tests/numerical/test_perplexity_reference.py::test_perplexity_matches_hand_computed_reference`
  - [ ] **AC-083:** **Given** a completed sensitivity run, **when** the report is validated, **then** every probed `(layer, rank)` has `delta_ppl` and `kl_divergence`, and the report embeds dataset SHA-256 and seed.
    - *Verification Test:* `tests/integration/test_hardware_and_profiling.py::test_sensitivity_report_schema_and_resume`
  - [ ] **AC-084:** **Given** a profiling run, **when** weights are hashed before and after, **then** the hashes are equal (`max_abs_delta == 0.0`).
    - *Verification Test:* `tests/integration/test_hardware_and_profiling.py::test_activation_collector_restores_model`
  - [ ] **AC-085:** **Given** local JSONL/text calibration data, **when** loaded with a seed, **then** sample order is deterministic and identical across runs; in `--offline` mode any network attempt raises `OfflineViolationError`.
    - *Verification Test:* `tests/integration/test_hardware_and_profiling.py::test_calibration_loader_is_deterministic`
  - [ ] **AC-086:** **Given** an untested rank, **when** the report is generated, **then** no sensitivity value is synthesised: the field is absent or explicitly `null` with `reason="not_probed"`.
    - *Verification Test:* `tests/integration/test_hardware_and_profiling.py::test_no_fabricated_sensitivity_for_unprobed_ranks`
  - [ ] **AC-087:** **Given** an interrupted sensitivity run, **when** resumed, **then** completed `(layer, rank)` pairs are reused (verified by call counters) and a config/source-hash mismatch raises `IncompatibleResumeError`.
    - *Verification Test:* `tests/integration/test_sensitivity_resume.py::test_resume_reuses_completed_pairs_and_guards_signature`

### Feature F-11: Budget Allocation, Pareto Search and Planning
- **REQ-11:** `optimizer/` assigns, per eligible layer, a decomposition method, tensorisation order, bond rank, precision, quantization policy, and skip/compress decision, subject to explicit constraints; emits a deterministic Pareto set and a reproducible `compression_plan.yaml`.
  - [ ] **AC-090:** **Given** the same sensitivity report, config and seed, **when** `plan` runs twice, **then** the two `compression_plan.yaml` files are byte-identical (SHA-256 equal).
    - *Verification Test:* `tests/unit/test_planner.py::test_plan_is_deterministic`
  - [ ] **AC-091:** **Given** a plan, **when** it is validated against its declared constraints, **then** every constraint holds; if impossible, `InfeasiblePlanError` names the binding constraint, the requested value and the best achievable value.
    - *Verification Test:* `tests/unit/test_planner.py::test_infeasible_target_raises_with_binding_constraint`
  - [ ] **AC-092:** **Given** an evaluated candidate pool, **when** the Pareto front is computed, **then** no returned point is dominated by another returned point (pairwise check on all objectives).
    - *Verification Test:* `tests/unit/test_planner.py::test_pareto_front_is_non_dominated`
  - [ ] **AC-093:** **Given** the five objective profiles, **when** applied to the same candidate pool, **then** the selected plans differ on at least one layer **or** the report explains why they coincide, and each profile's weights are recorded in the plan.
    - *Verification Test:* `tests/unit/test_planner.py::test_objective_profiles_are_recorded_and_can_change_the_plan`
  - [ ] **AC-094:** **Given** a plan, **when** the summary is produced, **then** `parameter_reduction`, `serialized_size_reduction` and `peak_memory_reduction` are separate, individually justified fields.
    - *Verification Test:* `tests/unit/test_planner.py::test_summary_metrics_are_separate`
  - [ ] **AC-095:** **Given** a layer marked `skip`, **when** the plan is applied, **then** that layer remains dense and appears in `summary.skipped_layers[]` with a machine-readable `reason`.
    - *Verification Test:* `tests/unit/test_planner.py::test_skipped_layers_carry_a_reason`
  - [ ] **AC-096:** **Given** a plan file, **when** provenance is inspected, **then** algorithm name, search-space bounds, candidate count, seed and software versions are present.
    - *Verification Test:* `tests/unit/test_planner.py::test_plan_provenance_is_complete`

### Feature F-12: Model Surgeon and Architecture Integration
- **REQ-12:** `surgeon/` resolves architectures through an adapter registry (name patterns are a fallback, never the only mechanism), replaces eligible layers safely, supports block offloading and streaming decomposition under an explicit memory budget, and never mutates the source artifact.
  - [ ] **AC-100:** **Given** a supported model, **when** surgery runs, **then** only eligible projections are replaced; embeddings and `lm_head` remain dense by default, and tied embeddings stay tied.
    - *Verification Test:* `tests/integration/test_pipeline_synthetic.py::test_artifact_is_smaller_and_loads`
  - [ ] **AC-101:** **Given** `in_place=False`, **when** surgery completes, **then** the source model's config hash and weight hashes are unchanged.
    - *Verification Test:* `tests/integration/test_pipeline_synthetic.py::test_in_place_flag_is_explicit`
  - [ ] **AC-102:** **Given** a synthetic decoder of 4 blocks, **when** the full tensorize→replace→forward→save pipeline runs, **then** the artifact is smaller than the source, logits reconstruction error is reported, and reload works.
    - *Verification Test:* `tests/integration/test_pipeline_synthetic.py`
  - [ ] **AC-103 [L]:** **Given** a locally cached tiny HF model, **when** compressed and reloaded offline, **then** generation runs end-to-end and the quality delta is reported.
    - *Verification Test:* `tests/integration/test_pipeline_tiny_hf.py`
  - [ ] **AC-104:** **Given** a synthetic 8-block model and a RAM budget, **when** block-offloaded processing runs, **then** measured peak RAM stays under the budget and each block is processed exactly once.
    - *Verification Test:* `tests/integration/test_pipeline_contract_gaps.py::test_block_scheduler_processes_each_block_once_under_budget`
  - [ ] **AC-105:** **Given** an unknown architecture, **when** inspection runs, **then** `UnsupportedArchitectureError` names the class and no partial modification occurs.
    - *Verification Test:* `tests/integration/test_pipeline_synthetic.py::test_unknown_architecture_raises_without_mutation`
  - [ ] **AC-106:** **Given** a compressed artifact, **when** reloaded, **then** model config, tokenizer files, generation config and attention implementation metadata are present and equal to the source values.
    - *Verification Test:* `tests/integration/test_artifact_metadata_preserved.py::test_source_metadata_files_are_copied_and_reloadable`
  - [ ] **AC-107:** **Given** a compression run killed mid-way (simulated exception), **when** the process exits, **then** the source is intact and no partial artifact directory is left behind (temp dir removed or clearly marked `incomplete`).
    - *Verification Test:* `tests/integration/test_pipeline_contract_gaps.py::test_failed_artifact_write_leaves_no_partial_directory`

### Feature F-13: Serialization, Manifest and Integrity
- **REQ-13:** `serialization/` stores tensors in safetensors and metadata in a versioned JSON manifest with SHA-256 integrity, schema validation, path-traversal protection and fail-closed loading.
  - [ ] **AC-110:** **Given** a compressed model, **when** saved and loaded, **then** parameters are bit-identical and forward output matches exactly (CPU/fp32).
    - *Verification Test:* `tests/security/test_artifact_security.py::test_roundtrip_is_bit_identical`
  - [ ] **AC-111:** **Given** a manifest with a missing required key or an extra unknown key, **when** validated, **then** `ManifestSchemaError` reports the JSON pointer of the offending field.
    - *Verification Test:* `tests/security/test_artifact_security.py::test_manifest_error_names_the_json_pointer`
  - [ ] **AC-112:** **Given** a tensor file with one flipped byte, **when** loading, **then** `IntegrityError` is raised naming the file and both expected/actual digests, and no model object is returned.
    - *Verification Test:* `tests/security/test_artifact_security.py::test_verify_detects_tampered_tensor`
  - [ ] **AC-113:** **Given** a manifest containing `../`, absolute paths, or a symlink escaping the artifact root, **when** loading, **then** `UnsafePathError` is raised before any file read (asserted via a patched `open` that fails the test if called).
    - *Verification Test:* `tests/security/test_artifact_security.py::test_traversal_rejected`
  - [ ] **AC-114:** **Given** an artifact containing `pytorch_model.bin` instead of safetensors, **when** loading with default settings, **then** `UnsupportedFormatError` explains the refusal and the safe alternative.
    - *Verification Test:* `tests/security/test_artifact_security.py::test_pickle_artifact_refused`
  - [ ] **AC-115:** **Given** a manifest whose tensor `shape`/`dtype` disagree with the file, **when** loading, **then** every offending tensor is listed with expected vs actual, and loading aborts.
    - *Verification Test:* `tests/security/test_artifact_security.py::test_oversized_declared_dimensions_rejected_before_allocation`
  - [ ] **AC-116:** **Given** `format_version` newer than supported, **when** loading, **then** the loader refuses with the supported range; a registered migration is applied only when explicitly enabled.
    - *Verification Test:* `tests/security/test_artifact_security.py::test_unknown_format_version_refused`
  - [ ] **AC-117:** **Given** a `config.json` with `auto_map`/`trust_remote_code` requirements, **when** loading, **then** the loader fails closed with an actionable message and never imports model-repository code.
    - *Verification Test:* `tests/integration/test_pipeline_contract_gaps.py::test_trust_remote_code_is_never_allowed`

### Feature F-14: Healing and Knowledge Distillation
- **REQ-14:** `healing/` restores quality via SFT (Mode A), logit distillation (Mode B) and optional intermediate-representation distillation (Mode C), with teacher caching strategies, gradient accumulation/checkpointing, AMP with safe fallback, early stopping and resumable checkpoints. The teacher is immutable. Improvement is never assumed.
  - [ ] **AC-120:** **Given** a synthetic learnable fixture, **when** SFT healing runs for 200 steps with a fixed seed, **then** validation loss drops ≥ 20% relative **or** the run reports `improvement=false` and keeps the best checkpoint.
    - *Verification Test:* `tests/integration/test_healing.py::test_healing_reduces_loss_on_learnable_fixture`
  - [ ] **AC-121:** **Given** a 2×3 logits fixture, **when** the distillation loss is computed, **then** it matches a hand-computed reference within `1e-6` (temperature scaling, `ignore_index` masking, `alpha` weighting, `batchmean` reduction).
    - *Verification Test:* `tests/integration/test_healing.py::test_loss_matches_hand_computed_reference`
  - [ ] **AC-122:** **Given** a healing run, **when** teacher parameters are inspected before/after, **then** hashes match, `requires_grad` is `False`, and no optimizer state references teacher tensors.
    - *Verification Test:* `tests/integration/test_healing.py::test_healing_with_teacher_keeps_teacher_untouched`
  - [ ] **AC-123:** **Given** a teacher cache, **when** teacher id/hash, dataset hash, temperature or top-k changes, **then** the cache is invalidated with an explicit reason.
    - *Verification Test:* `tests/unit/test_benchmarks.py::test_teacher_cache_invalidation`
  - [ ] **AC-124:** **Given** top-k distillation, **when** the result is recorded, **then** `approximation="top_k"`, `k`, and `retained_mass` are stored, and no code path labels it as exact KL.
    - *Verification Test:* `tests/integration/test_healing.py::test_topk_reports_retained_mass_and_is_not_labeled_exact`
  - [ ] **AC-125:** **Given** a checkpoint at step N, **when** resumed, **then** optimizer, scheduler, RNG and dataloader position are restored and step N+1 loss matches the uninterrupted run within `1e-6`.
    - *Verification Test:* `tests/integration/test_checkpoint_resume.py::test_resume_restores_optimizer_scheduler_and_rng`
  - [ ] **AC-126:** **Given** a healing config, **when** gradients are inspected, **then** only declared trainable components have non-`None` gradients.
    - *Verification Test:* `tests/integration/test_healing.py::test_only_declared_components_are_trainable`
  - [ ] **AC-127:** **Given** a run whose validation loss worsens, **when** it finishes, **then** the pre-healing artifact is retained and `selected_checkpoint="pre_healing"` is recorded.
    - *Verification Test:* `tests/integration/test_healing.py::test_no_regression_selects_pre_healing_checkpoint`

### Feature F-15: Hybrid Quantization
- **REQ-15:** `quantizer/` provides fp32/fp16/bf16/int8/int4/NF4 with group-wise scaling, capability checks, a clearly-labelled pure-PyTorch reference path, and policy enforcement that never silently quantizes excluded components.
  - [ ] **AC-130:** **Given** group size `g`, **when** affine quantization round-trips, **then** per-group scale/zero-point are recorded and `‖W-Ŵ‖_∞ ≤ scale/2` per group.
    - *Verification Test:* `tests/numerical/test_quantization.py::test_affine_error_within_group_bound`
  - [ ] **AC-131:** **Given** the same fixture, **when** int8 and int4 reference paths run, **then** int8 error `≤` int4 error and both are reported.
    - *Verification Test:* `tests/numerical/test_quantization.py::test_int8_beats_int4`
  - [ ] **AC-132:** **Given** a policy excluding MPO cores, **when** quantization completes, **then** core dtypes are unchanged and the policy is echoed in metadata.
    - *Verification Test:* `tests/numerical/test_quantization.py::test_mpo_cores_are_never_quantized_by_default`
  - [ ] **AC-133:** **Given** bitsandbytes absent, **when** NF4 is requested, **then** either `BackendUnavailableError` is raised (strict) or the reference path is used with `reference_fallback=true`.
    - *Verification Test:* `tests/unit/quantizer/test_bnb_availability.py::test_bitsandbytes_absent_uses_labelled_reference_fallback`
  - [ ] **AC-134:** **Given** a quantized artifact, **when** loaded, **then** every quantization parameter in the manifest matches the stored tensors.
    - *Verification Test:* `tests/integration/test_quantized_roundtrip.py`
  - [ ] **AC-135:** **Given** calibration activations, **when** quantization error is measured, **then** output-space MSE per layer is reported in addition to weight-space error.
    - *Verification Test:* `tests/numerical/test_quantization.py::test_activation_space_reports_output_mse`
  - [ ] **AC-136:** **Given** a quantized compressed model, **when** the runtime executes it, **then** generation completes and the accuracy delta vs the unquantized compressed model is reported.
    - *Verification Test:* `tests/integration/test_quantized_generation.py`

### Feature F-16: Inference Runtime
- **REQ-16:** `runtime/` executes dense, MPO and mixed models with backend selection, device placement, memory budgeting, batch inference, prefill/decode separation, KV-cache management and optional compilation — with no dependency on the compression pipeline.
  - [ ] **AC-140 [L]:** **Given** a tiny model and a fixed prompt, **when** greedy generation runs through the runtime and through Transformers, **then** the token sequences are identical, or the divergence index and numerical cause are reported.
    - *Verification Test:* `tests/integration/test_pipeline_tiny_hf.py::test_runtime_matches_transformers_greedy`
  - [ ] **AC-141 [P]:** **Given** a runtime benchmark, **when** measured, **then** prefill and decode latencies are reported separately, decode as ms/token with median/p90 over ≥5 runs.
    - *Verification Test:* `tests/integration/test_runtime.py::test_prefill_and_decode_are_measured_separately`
  - [ ] **AC-142:** **Given** a generation run, **when** memory is reported, **then** KV-cache bytes are a separate metric from weight bytes and activation bytes.
    - *Verification Test:* `tests/integration/test_runtime.py::test_kv_bytes_reported_separately`
  - [ ] **AC-143:** **Given** a device-placement policy, **when** a required device is missing, **then** `DeviceUnavailableError` is raised and the realised placement of every layer is never misreported.
    - *Verification Test:* `tests/integration/test_runtime.py::test_device_scheduler_refuses_missing_cuda`
  - [ ] **AC-144:** **Given** a memory budget, **when** the next allocation would exceed it, **then** a typed `MemoryBudgetExceededError` is raised before the allocation (verified with a spy allocator).
    - *Verification Test:* `tests/integration/test_runtime.py::test_memory_budget_refuses_before_allocating`
  - [ ] **AC-145:** **Given** `batch>1`, stop tokens, `max_new_tokens` and a seed, **when** sampling runs twice, **then** outputs are identical and stop handling is correct.
    - *Verification Test:* `tests/integration/test_runtime.py::test_generation_is_deterministic`
  - [ ] **AC-146:** **Given** the runtime package, **when** the import graph is computed, **then** no module under `runtime/` imports `surgeon`, `healing`, `optimizer` or `serialization.loader` (only `serialization` data types).
    - *Verification Test:* `tests/unit/runtime/test_no_compression_imports.py::test_runtime_does_not_import_the_compression_pipeline`
  - [ ] **AC-147:** **Given** `compile=True`, **when** outputs are compared with eager, **then** they agree within `1e-5` and disabling compilation changes nothing semantically.
    - *Verification Test:* `tests/integration/test_runtime_compile_toggle.py::test_compile_toggle_preserves_outputs_or_reports_unavailable`

### Feature F-17: Experiment Tracking and Reproducibility
- **REQ-17:** `experiments/` records a unique run id, the resolved config, environment fingerprint, seeds, hardware profile, timings, memory, metrics and artifact hashes; it supports comparison and safe resume.
  - [ ] **AC-150:** **Given** any pipeline command, **when** it runs, **then** a run directory exists containing `config.yaml`, `environment.json`, `metrics.json` and `artifacts.sha256`.
    - *Verification Test:* `tests/unit/test_experiments.py::test_run_directory_has_required_files`
  - [ ] **AC-151:** **Given** identical seed and config on the same hardware, **when** two runs complete, **then** their metric JSONs are equal after removing timing fields.
    - *Verification Test:* `tests/unit/test_experiments.py::test_identical_runs_share_config_and_environment`
  - [ ] **AC-152:** **Given** a resume request whose source-model hash or config hash differs, **when** resuming, **then** `IncompatibleResumeError` is raised naming the differing field.
    - *Verification Test:* `tests/unit/test_experiments.py::test_resume_guards_compare_config_and_source_hashes`
  - [ ] **AC-153:** **Given** multiple runs, **when** compared, **then** a table with per-metric deltas is produced and non-comparable runs are flagged.
    - *Verification Test:* `tests/unit/test_experiments.py::test_comparison_reports_deltas`
  - [ ] **AC-154:** **Given** an environment fingerprint, **when** inspected, **then** it contains Python, torch, numpy, CUDA/cuDNN versions, device name, dtype policy and seed.
    - *Verification Test:* `tests/unit/test_experiments.py::test_environment_fingerprint_fields`

### Feature F-18: Benchmarking and Scientific Validation
- **REQ-18:** `benchmarks/` provides a reproducible harness with warmup, repeated measurement, CUDA synchronisation, peak-memory reset, raw sample retention, and honest reporting of prefill/decode latency, throughput, quality and size metrics independently.
  - [ ] **AC-160:** **Given** a benchmark run, **when** results are inspected, **then** `n_iterations ≥ 5`, warmup is recorded, and `median/p90/std` are present with the raw samples stored.
    - *Verification Test:* `tests/unit/test_benchmarks.py::test_statistics_include_raw_samples`
  - [ ] **AC-161:** **Given** `--offline`, **when** a dataset is missing locally, **then** the run fails with `DatasetUnavailableError` and performs no network call.
    - *Verification Test:* `tests/unit/test_benchmarks.py::test_offline_dataset_is_never_downloaded`
  - [ ] **AC-162:** **Given** a completed benchmark, **when** the report is generated, **then** `benchmark_report.md` contains `## Methodology` and `## Limitations`, and `benchmark_results.json` validates against its schema.
    - *Verification Test:* `tests/unit/test_benchmarks.py::test_benchmark_report_contract`
  - [ ] **AC-163:** **Given** any report, **when** size/quality claims are checked, **then** parameter reduction, serialized reduction, peak VRAM, peak RAM, compression time, PPL and latencies are all distinct fields; no aggregate single "compression %" substitutes for them.
    - *Verification Test:* `tests/unit/test_benchmarks.py::test_metrics_are_kept_separate`
  - [ ] **AC-164:** **Given** a model that fails to load, **when** the benchmark runs, **then** it aborts with a typed error and writes `status="failed"` — never fabricated numbers.
    - *Verification Test:* `tests/unit/test_benchmarks.py::test_failure_report_fabricates_nothing`
  - [ ] **AC-165:** **Given** two runs on different hardware, **when** compared, **then** the comparison refuses unless `--allow-cross-hardware` is passed, and the hardware fingerprints are printed.
    - *Verification Test:* `tests/unit/test_experiments.py::test_cross_hardware_runs_are_flagged`

### Feature F-19: Command Line Interface
- **REQ-19:** `cli.py` implements all documented commands as thin, fully-wired orchestration over the SDK, with `--help`, config files, structured logging, offline mode, dry-run, deterministic output directories and stable exit codes.
  - [ ] **AC-170:** **Given** the CLI, **when** `--help` is invoked for the root and every subcommand, **then** exit code is 0 and required options are documented.
    - *Verification Test:* `tests/integration/test_cli.py::test_help_for_every_command`
  - [ ] **AC-171:** **Given** a host missing GPU/Triton, **when** `doctor` runs, **then** exit code 0 and a structured report listing missing capabilities as information, not failure.
    - *Verification Test:* `tests/integration/test_cli.py::test_doctor_succeeds_without_gpu`
  - [ ] **AC-172:** **Given** a non-existent input path, **when** any command runs, **then** exit code 2, an actionable message, and no traceback unless `--debug`.
    - *Verification Test:* `tests/integration/test_cli.py::test_missing_path_exits_2`
  - [ ] **AC-173:** **Given** `compress --dry-run`, **when** run, **then** the resolved plan and resource estimates are printed and no artifact is written.
    - *Verification Test:* `tests/integration/test_cli.py::test_compress_dry_run_writes_nothing`
  - [ ] **AC-174:** **Given** `--log-format json`, **when** any command runs, **then** stdout/stderr are valid JSON lines with `level`, `event`, `run_id`.
    - *Verification Test:* `tests/unit/test_logging.py::test_json_logging_emits_one_object_per_line`
  - [ ] **AC-175:** **Given** `--offline`, **when** any code attempts a socket connection, **then** `OfflineViolationError` is raised (enforced by a socket guard installed at process start).
    - *Verification Test:* `tests/security/test_hardening.py::test_offline_guard_blocks_external_connections`
  - [ ] **AC-176:** **Given** a tampered artifact, **when** `verify` runs, **then** exit code 3 and the offending file path + digest mismatch are printed.
    - *Verification Test:* `tests/integration/test_cli.py::test_verify_good_artifact`
  - [ ] **AC-177:** **Given** the exit-code table, **when** each error class is triggered, **then** the documented code is returned (0 ok, 2 usage, 3 integrity, 4 infeasible, 5 unsupported, 6 numerical).
    - *Verification Test:* `tests/integration/test_cli.py::test_bad_artifact_exits_3`
  - [ ] **AC-178:** **Given** a CLI command, **when** instrumented with a spy on the SDK entry point, **then** the SDK function is called exactly once with parsed arguments (no logic duplicated in `cli.py`).
    - *Verification Test:* `tests/integration/test_cli.py::test_compress_delegates_to_the_sdk`

### Feature F-20: Security and Local Sovereignty
- **REQ-20:** The package performs no telemetry, requires no network, loads no arbitrary serialized code, validates all artifacts, and fails closed on suspicious input. See `SECURITY_AUDIT.md` for the full threat model.
  - [ ] **AC-180:** **Given** the package import graph, **when** scanned, **then** no HTTP client (`requests`, `httpx`, `urllib.request`, `aiohttp`) is imported anywhere in `src/tensorcompact` except inside an explicitly-labelled offline guard test double.
    - *Verification Test:* `tests/security/test_hardening.py::test_no_http_clients_anywhere`
  - [ ] **AC-181:** **Given** a YAML config containing `!!python/object/apply:os.system`, **when** parsed, **then** it is rejected by `safe_load` with a typed error.
    - *Verification Test:* `tests/security/test_hardening.py::test_yaml_python_object_rejected`
  - [ ] **AC-182:** **Given** a crafted artifact path set, **when** resolved, **then** traversal and symlink escapes are rejected before any I/O.
    - *Verification Test:* `tests/security/test_artifact_security.py::test_traversal_rejected`
  - [ ] **AC-183:** **Given** a JSON manifest with `NaN`, duplicate keys or a 10 MB string, **when** parsed, **then** it is rejected with a size/shape limit error.
    - *Verification Test:* `tests/security/test_hardening.py::test_json_nan_rejected`
  - [ ] **AC-184:** **Given** the dependency set, **when** `pip-audit` runs in CI, **then** no unaccepted advisory remains; accepted advisories are listed with justification in `SECURITY_AUDIT.md §4`.
    - *Verification Test:* `.github/workflows/ci.yml`
  - [ ] **AC-185:** **Given** the repository, **when** the secret scan runs, **then** no credentials are found and generated logs contain no absolute home paths by default.
    - *Verification Test:* `scripts/scan_secrets.sh` + CI job
  - [ ] **AC-186:** **Given** the source tree, **when** grepped, **then** `torch.load` appears only with `weights_only=True` (or not at all), enforced by CI.
    - *Verification Test:* `scripts/check_forbidden_apis.py` in CI
  - [ ] **AC-187:** **Given** temp-file usage, **when** created, **then** permissions are `0600` (files) / `0700` (dirs) and cleanup happens on failure paths.
    - *Verification Test:* `tests/security/test_temp_permissions.py::test_atomic_write_is_owner_only`
  - [ ] **AC-188:** **Given** an artifact directory containing a `.pth`, `.so` or `__init__.py` shim, **when** loading, **then** loading fails closed listing the suspicious entries.
    - *Verification Test:* `tests/security/test_artifact_security.py::test_executable_entry_refused`

### Feature F-21: Packaging, CI and Documentation
- **REQ-21:** The project installs cleanly on Python 3.11/3.12, passes format/lint/type/test gates, documents every public symbol, and describes capabilities honestly.
  - [ ] **AC-200:** **Given** a clean venv on 3.11 and 3.12, **when** `pip install -e .` runs without extras, **then** `import tensorcompact` succeeds and imports no optional dependency.
    - *Verification Test:* `.github/workflows/ci.yml`
  - [ ] **AC-201:** **Given** the repository, **when** CI runs, **then** `ruff format --check`, `ruff check`, `mypy`, `pytest -m "not gpu and not slow"` and the security tests all pass.
    - *Verification Test:* `.github/workflows/ci.yml`
  - [ ] **AC-202:** **Given** the package, **when** pydocstyle rules run and docs build, **then** no undocumented public symbol remains.
    - *Verification Test:* `ruff check --select D` + `mkdocs build --strict`
  - [ ] **AC-203:** **Given** `README.md`, **when** reviewed against the implementation, **then** every command shown exists, every claim is backed by a test or a recorded benchmark, and unsupported features are listed as unsupported.
    - *Verification Test:* `scripts/validate_contracts.py --check-readme`
  - [ ] **AC-204:** **Given** the five contracts, **when** `python scripts/validate_contracts.py` runs, **then** exit code 0 (referential integrity, no dependency cycles, every AC owned by a task).
    - *Verification Test:* `scripts/validate_contracts.py`
  - [ ] **AC-205:** **Given** a release tag, **when** release files are inspected, **then** `CHANGELOG.md`, `SECURITY.md`, `CONTRIBUTING.md`, `LICENSE` exist and match the released version.
    - *Verification Test:* `scripts/validate_contracts.py --check-release-files`

---

## 4. INTERFACE & OUTPUT CONTRACT (`@ui-artisan` Gate)

The product surface is a **CLI + structured reports**, not a web UI. The equivalent craft standard applies to terminal output and generated markdown/JSON reports.

- **Visual Direction:** Dense technical instrumentation. Monochrome base with a single semantic accent. Tabular numerals for metrics. No decorative boxes, no emoji-as-status. Every number carries a unit.
- **Design tokens** (`src/tensorcompact/cli/theme.py`, Phase 6):
  - `--bg-canvas: #0B0E14` · `--bg-surface: #141922` · `--bg-elevated: #1C2330`
  - `--border-subtle: #2A3242` · `--border-strong: #3D4759`
  - `--text-primary: #E6EAF2` · `--text-secondary: #A8B2C4` · `--text-muted: #6E7A90`
  - `--accent-primary: #4C8DFF` · `--accent-foreground: #0B0E14`
  - `--status-ok: #3FB950` · `--status-warn: #D29922` · `--status-danger: #F85149` · `--status-blocked: #A371F7`
  - Typography: system mono for numerics (`JetBrains Mono`, `Berkeley Mono`, fallback `ui-monospace`); system sans for prose. Spacing strict 2-character grid inside tables.
- **Mandatory output states (every data-driven view/report):**
  - [ ] **Loading State:** progress with *counts and phase names* (e.g. `decompose 7/28 layers · 41% · eta 3m12s`), never an indefinite spinner without context. Long operations emit heartbeat lines with elapsed time.
  - [ ] **Empty State:** explicit message + the exact next command to produce data (e.g. `no runs found in ./runs — run: tensorcompact profile --model ...`). Never an empty table with headers only.
  - [ ] **Error State:** every failure prints (1) what failed, (2) why, (3) the exact remediation command, (4) the exit code. Recoverable failures must name the resume command.
- **Responsiveness & Accessibility (terminal equivalent):**
  - [ ] Layout must be readable at `80`, `120` and `200` columns: tables degrade to stacked key/value blocks below 100 columns; no horizontal truncation of metrics.
  - [ ] `NO_COLOR`, `FORCE_COLOR` and non-TTY detection are honoured; status is never encoded by colour alone (always `[OK]`, `[WARN]`, `[FAIL]`, `[BLOCKED]` labels). Contrast ratio ≥ 4.5:1 for all tokens on `--bg-canvas`. Full keyboard-free operation (CLI), plus `Ctrl-C` must leave a resumable state.

---

## 5. EDGE CASES & ERROR HANDLING MATRIX

| Scenario | Trigger | Expected System Behavior | Exit Code |
| :--- | :--- | :--- | :--- |
| Malformed configuration | Unknown key, wrong type, out-of-range rank | Reject before any model load; list every offending JSON pointer | `2` |
| Missing/invalid model path | Path absent, not a directory, no config.json | Typed `ModelNotFoundError` + remediation command; no traceback | `2` |
| Offline violation | Any socket attempt under `--offline` | `OfflineViolationError`; process aborts before side effects | `5` |
| Corrupted artifact | SHA-256 mismatch | `IntegrityError` with file + expected/actual; refuse to load | `3` |
| Path traversal / symlink escape | Crafted manifest | `UnsafePathError` before I/O | `3` |
| Unsupported architecture | Unknown model class | `UnsupportedArchitectureError` naming the class; zero mutation | `5` |
| Infeasible plan | Constraints unsatisfiable | `InfeasiblePlanError` with binding constraint + best achievable | `4` |
| Insufficient memory | Projected peak > budget | `InsufficientResourcesError` before allocation; suggest smaller `--block-budget` | `4` |
| Numerical failure | NaN/Inf weights, singular covariance | `NumericalError` naming the mode/layer; no silent clamping | `6` |
| Backend unavailable | Triton requested on CPU | `BackendUnavailableError`; never a silent fallback | `5` |
| Interrupted operation | SIGINT / crash mid-compression | Source intact; temp dir removed or marked `incomplete`; resume command printed | `130` |
| Empty dataset | Zero usable samples after filtering | `EmptyDatasetError`; refuse to run sensitivity/healing | `2` |
| Teacher/student tokenizer mismatch | Different vocab hash | `VocabularyMismatchError`; distillation refused | `5` |
| Duplicate run id | Collision in run directory | Suffix with short hash; log the rename | `0` |
| Disk exhausted mid-save | `ENOSPC` | Artifact marked failed; partial files removed; actionable message | `4` |

---

## 6. MATHEMATICAL SPECIFICATION

> This section is normative. Any implementation whose tensor convention differs from §6.1–§6.3 is incorrect regardless of test results elsewhere. Derivations and citations live in `docs/mathematical-foundations/`.

### 6.1 Notation and index conventions

- Weight matrix `W ∈ ℝ^{M×N}`; linear layer `y = Wx + b`, `x ∈ ℝ^N`, `y ∈ ℝ^M`.
- Tensorisation order `d ∈ {2,3,4,…}` with factorisations
  `M' = ∏_{k=1}^{d} m_k`, `N' = ∏_{k=1}^{d} n_k`, and `M' ≥ M`, `N' ≥ N` (padding allowed).
- Indices split in **C order (row-major)**, most significant mode first:
  `i = Σ_{k=1}^{d} i_k · ∏_{j=k+1}^{d} m_j`, `j = Σ_{k=1}^{d} j_k · ∏_{j=k+1}^{d} n_j`,
  with `i_k ∈ [0, m_k)`, `j_k ∈ [0, n_k)`.
- Physical site dimension `p_k = m_k · n_k`, site index `s_k = i_k · n_k + j_k` (row-major inside the site).
- **Critical implementation note:** the mapping `(M', N') → (m_1,…,m_d, n_1,…,n_d)` is a *view* (`reshape`), but `(m_1,…,m_d, n_1,…,n_d) → (m_1,n_1,m_2,n_2,…)` is a **permutation, i.e. a copy**, not a view. Implementations must not treat it as free; the additional `M'N'` allocation is part of the memory budget (`AC-016`).

### 6.2 Tensor representation

`𝓦 ∈ ℝ^{m_1×n_1×…×m_d×n_d}`, `𝓦[i_1,j_1,…,i_d,j_d] = W[i,j]` under §6.1.
Equivalently, viewing each site as a single physical leg: `𝓦 ∈ ℝ^{p_1×…×p_d}`.

### 6.3 MPO / TT decomposition

Cores `G_k ∈ ℝ^{r_{k-1}×m_k×n_k×r_k}` with boundary ranks `r_0 = r_d = 1`. Reconstruction:

`W̃[i,j] = Σ_{α_1…α_{d-1}} ∏_{k=1}^{d} G_k[α_{k-1}, i_k, j_k, α_k]`

equivalently, with `p_k` legs, `W̃ = G_1 × G_2 × … × G_d` followed by the inverse reshape of §6.1.

**Storage:** `params = Σ_{k=1}^{d} r_{k-1} m_k n_k r_k` (excluding bias). Truncation achieves compression iff `params < MN`.

### 6.4 TT-SVD algorithm (normative)

Input `𝓦`, rank policy, `r_0 = 1`, `C_0 = 𝓦` reshaped to `(p_1,…,p_d)`.

For `k = 1 … d-1`:
1. Matricise: `C_{k-1}` with shape `(r_{k-1}, p_k, p_{k+1},…,p_d)` → `X_k ∈ ℝ^{(r_{k-1} p_k) × (∏_{j>k} p_j)}`.
2. `X_k = U Σ Vᵀ` (economy SVD, in fp32 or fp64 per config; fp64 recommended for reference tests).
3. Choose `r_k` per the policy (§6.5), `r_k ≤ min(rank(X_k), full_rank)`.
4. `G_k = U[:, :r_k]` reshaped to `(r_{k-1}, m_k, n_k, r_k)`; absorb `Σ` per the canonical policy (§6.6).
5. `C_k = (Σ_{:r_k} Vᵀ_{:r_k})` reshaped to `(r_k, p_{k+1},…,p_d)`.
6. Record `ε_k² = Σ_{i>r_k} σ_i²` and `E_k = Σ_{i≤r_k} σ_i² / Σ_i σ_i²`.

Finally `G_d = C_{d-1}` reshaped to `(r_{d-1}, m_d, n_d, 1)`.

**Error identity (not merely a bound):** for the left-canonical construction above,
`‖W - W̃‖_F² = Σ_{k=1}^{d-1} ε_k²` exactly in exact arithmetic, because each discarded block is orthogonal to the retained subspace and `U` has orthonormal columns. `AC-032` verifies this accounting.

**Tolerance policy:** with per-step tolerance `δ_k` and `δ_k = ε / √(d-1) · ‖W‖_F`, the classical bound `‖W - W̃‖_F ≤ ε‖W‖_F` holds (Oseledets 2011). The reported per-step errors are the authoritative numbers; the bound is derived, never assumed.

**Quasi-optimality:** for ranks `r_k^opt` defined by the singular-value criterion at level `ε/√(d-1)`, TT-SVD yields `r_k ≤ k · r_k^opt`. Consequence: **TT-SVD is not optimal for a fixed rank vector**, and the spec forbids claiming so. Fixed-rank results are reported as "achieved", not "best possible".

### 6.5 Rank policies

| Policy | Definition | Constraint checked |
| :--- | :--- | :--- |
| `fixed` | `r_k = min(χ, full_rank_k, ∏_{j≤k} p_j, ∏_{j>k} p_j)` | `r_k ≤ χ` (`AC-034`) |
| `energy` | smallest `r` with `Σ_{i≤r} σ_i² / Σ_i σ_i² ≥ η` | achieved energy recorded (`AC-033`) |
| `tolerance` | smallest `r` with `√(Σ_{i>r} σ_i²) ≤ δ_k` | `ε_k ≤ δ_k` per step |
| `budget` | global parameter budget allocated greedily by marginal error per parameter | total `params ≤ budget` |

### 6.6 Canonical forms and singular-value absorption

Only the *representation* changes; all three reconstruct identically within tolerance (`AC-036`).

- `left`: `G_k ← U_{:r_k}`, residual absorbs `Σ`. All cores except the last are left-orthonormal (`G_kᵀG_k = I` on the fusion tree). Numerically preferred for the forward pass.
- `right`: sweep from the right; all cores except the first are right-orthonormal.
- `balanced`: split `Σ^{1/2}` between neighbouring cores. **Not a universal requirement**; used only when a symmetric spectrum is beneficial (e.g. quantization of individual cores).

### 6.7 Padding

Padding appends zeros: `W_pad = [[W, 0],[0,0]] ∈ ℝ^{M'×N'}`. Because padded input components are zero-padded in the forward path, `W_pad x_pad = W x` exactly, so padding is **lossless by construction** (not an approximation). Metadata `padded_in`, `padded_out`, `logical_in`, `logical_out`, `padding_overhead` is mandatory in the manifest. Leading/trailing zero rows or columns introduced by padding must be cropped from the output; padding strategy (trailing on every mode) is fixed and versioned so that artifacts are portable.

### 6.8 Activation-aware weighted decomposition

Objective for layer `l`:
`min_{Ŵ} J(Ŵ) = Tr[(W - Ŵ) H (W - Ŵ)ᵀ]`, `H = E[xxᵀ] + λI ≻ 0`, `H = LLᵀ` (lower Cholesky).

Since `J(Ŵ) = ‖(W - Ŵ)L‖_F² = ‖WL - ŴL‖_F²`, let `B = WL`.

**Matrix-rank case (exact result, may be claimed):** for the constraint `rank(Ŵ) ≤ r`, the optimum is `Ŵ* = B̂ L⁻¹` where `B̂` is the rank-`r` truncated SVD of `B`. Proof: `rank(ŴL) ≤ rank(Ŵ) ≤ r`, and `B̂` is the unconstrained Frobenius-optimal rank-`r` approximation of `B`; `L` is invertible so `Ŵ = B̂L⁻¹` is attainable and achieves the lower bound. Implemented via one triangular solve (`L` lower ⇒ solve `Lᵀ Xᵀ = B̂ᵀ` with `upper=True`); **explicit inversion is forbidden** (`AC-055`).

**Tensor-rank case (heuristic, must not be claimed as optimal):** the set `{Ŵ : TT-rank(Ŵ) ≤ 𝐫}` is *not* mapped onto `{B : TT-rank(B) ≤ 𝐫}` by right multiplication with `L⁻¹`. Therefore applying TT-SVD to `tensorise(B)` and unwhitening is a **projection heuristic**. Two sanctioned variants:
- `V-A (retensorise)`: `Ŵ = unwhiten(TT-SVD(tensorise(B)))`; the MPO structure is approximate by construction. Must report `weighted_error_regret` relative to the matrix-optimal weighted solution (`AC-056`).
- `V-B (absorb)`: absorb `L⁻¹` into the adjacent layer (graph-level fusion, e.g. the preceding projection or the residual stream scale). Exact for the layer pair, requires explicit graph support and is recorded as a *fused* transformation in the manifest.

Both variants must report the **measured** weighted error on held-out calibration samples, alongside the plain TT-SVD weighted error (`AC-054`). No user-facing text may state that whitened TT-SVD minimises `J` over tensor ranks.

### 6.9 `MPOLinear` forward and cost model

Input `x` with shape `(…, N)`, optional batch dims flattened to `B`. Zero-pad last dim to `N'`. Reshape to `(B, n_1, …, n_d)`.

Sequential contraction (`k = 1 … d`):
`Z_1[m_1, α_1] = Σ_{j_1} G_1[1, m_1, j_1, α_1] · x[j_1]`
`Z_k[m_1…m_k, α_k] = Σ_{m_{<k}}, α_{k-1}, j_k} Z_{k-1}[m_1…m_{k-1}, α_{k-1}] · G_k[α_{k-1}, m_k, j_k, α_k] · x[j_k]`

Output flattened over `(m_1…m_d)` in C order, then cropped to `M`, bias added.

**Cost model (used for path selection, `AC-074`):**
- FLOPs: `≈ 2B Σ_{k=1}^{d} (∏_{j≤k} m_j) · n_k · r_{k-1} · r_k`.
- Peak temporary elements: `B · max_k [ (∏_{j≤k} m_j) · r_k ] · c` where `c` is the backend's working-set constant (measured per backend).
- Dense reference: `2BMN` FLOPs, `BM` output elements.

**Honesty requirement:** MPO is FLOP-heavier than dense whenever `Σ_k (∏_{j≤k} m_j) n_k r_{k-1} r_k > MN`, which is the common case for large `χ`. Parameter reduction does not imply latency reduction; every benchmark must report both (`AC-075`, `AC-076`). Chunked execution over `B` bounds the peak temporary memory at a configured budget.

### 6.10 Quantization

- **Affine group-wise:** per group of `g` weights, `s = (w_max - w_min)/(2^b - 1)`, `z = round(-w_min/s)`, `q = clamp(round(w/s) + z, 0, 2^b-1)`, `ŵ = s(q - z)`. Bound: `|w - ŵ| ≤ s/2` per group (`AC-130`).
- **Symmetric integer:** `s = max|w| / (2^{b-1}-1)`, `q = clamp(round(w/s), -2^{b-1}+1, 2^{b-1}-1)`.
- **NF4:** 16 levels at normal-quantile midpoints, block-wise absmax scaling (`block_size=64`), following the QLoRA definition. The pure-PyTorch implementation is a **reference path**, labelled `reference_fallback=true`, never presented as a high-performance kernel (`AC-133`).
- **Accumulation:** dequantized values are accumulated in fp32 regardless of storage dtype.
- **Policy:** dense layers may be quantized; MPO cores are excluded by default (`AC-132`). Any deviation is explicit in the plan and in the manifest.

### 6.11 Distillation

`L = α T² · KL(softmax(z_t/T) ‖ softmax(z_s/T)) + (1-α) · CE(z_s, y)`

- `KL` uses `reduction="batchmean"` over non-ignored positions (documented; not `sum`, not `mean` over the vocab axis).
- `ignore_index = -100`; padded positions contribute neither to KL nor CE.
- `T > 0` required; default `T = 2.0`, `α = 0.5`. `T²` scaling is applied so gradients stay comparable across temperatures.
- **Vocabulary alignment:** teacher and student must share an identical tokenizer vocabulary hash. Mismatch is a hard error (`VocabularyMismatchError`), never silent truncation.
- **Top-k variant:** `L_k = -Σ_{i∈TopK(p_t)} p_t,i · log p_s,i` computed on the raw teacher probabilities restricted to the top-k support (not renormalised), and `retained_mass = Σ_{i∈TopK} p_t,i` is recorded. **This is not equivalent to full-distribution KL** and must be labelled `approximation="top_k"` (`AC-124`).

### 6.12 Metric definitions (single canonical definition each)

| Metric | Definition |
| :--- | :--- |
| Perplexity | `exp( (1/N_tok) Σ_t -log p(x_t \| x_{<t}) )`, token-weighted across the whole corpus; no per-document averaging |
| KL divergence | `(1/N_tok) Σ_t Σ_v p_t(v) log(p_t(v)/p_s(v))`, `p` clamped at `1e-12`; reported in nats |
| Parameter reduction | `1 - N_compressed / N_source`, element counts, padding included |
| Serialized size reduction | `1 - bytes_compressed / bytes_source` on disk after dtype/quantization |
| Effective parameters | Element count of stored tensors only (excludes padding that is stored but never read — reported separately) |
| Compression ratio | `N_source / N_compressed` |
| Peak VRAM / RAM | `torch.cuda.max_memory_allocated()` / `tracemalloc` or `psutil` RSS peak, reset before measurement |
| Prefill latency | Time for the first forward over the full prompt, ms |
| Decode latency | Time per generated token after prefill, ms/token |
| Throughput | Generated tokens / wall-clock second, excluding model load |
| Weighted reconstruction error | `√(J(Ŵ)/J(0))` with `J` from §6.8 |

### 6.13 Numerical tolerance policy

| Comparison | Relative tolerance |
| :--- | :--- |
| fp64 internal reference vs analytic | `1e-12` |
| fp32 vs fp64 reference | `1e-6` |
| bf16 vs fp32 reference | `1e-2` |
| fp16 vs fp32 reference | `1e-3` |
| GPU vs CPU, same dtype (fp32) | `1e-5` |
| Backend equivalence (compile/eager, fp32) | `1e-5` |
| Triton fp32 / bf16 vs eager | `1e-5` / `1e-3` |
| Finite-difference gradient check | `1e-4` |

TF32 must be disabled during numerical tests (`torch.backends.cuda.matmul.allow_tf32 = False`) and its state recorded in the result.

### 6.14 Determinism policy

- Seeds: `torch.manual_seed`, `numpy.random.default_rng`, and dataloader shuffling are all derived from one recorded master seed.
- CPU SVD/eigh are deterministic for identical inputs and library versions; this is asserted in tests.
- `torch.use_deterministic_algorithms(True)` is enabled where supported; operations that cannot be made deterministic are listed in `docs/architecture/determinism.md` and flagged in run records.
- Bit-identical reproduction is only promised on the same hardware + same library versions (documented in `AC-151`).

---

## 7. INTERFACES

### 7.1 Python SDK (public surface, Phase 1+)

```python
# tensorcompact.hardware
def detect_hardware(*, probe_backends: bool = True) -> HardwareProfile: ...
def estimate_resources(plan: CompressionPlan, profile: HardwareProfile) -> ResourceEstimate: ...
def assert_resources_available(est: ResourceEstimate, *, safety_factor: float = 1.15) -> None: ...

# tensorcompact.math
def optimize_tensorization(M: int, N: int, *, orders: tuple[int, ...] = (2, 3, 4),
                           cost: CostModel | None = None, alignment: int = 1,
                           max_padding_overhead: float = 0.05) -> TensorizationCandidate: ...
def tensorsplit(M: int, N: int, *, order: int) -> TensorShape: ...
def tt_svd(W: torch.Tensor, *, shape: TensorShape, policy: RankPolicy,
           canonical: Literal["left", "right", "balanced"] = "left",
           dtype: torch.dtype = torch.float32) -> MPOResult: ...
def activation_aware_mpo(W: torch.Tensor, covariance: torch.Tensor, *,
                         shape: TensorShape, policy: RankPolicy,
                         lam: float = 1e-5) -> MPOResult: ...
def decompose(method: str, W: torch.Tensor, **kwargs: Any) -> DecompositionResult: ...

# tensorcompact.profiler
def collect_activations(model: Any, dataset: CalibrationData, *, layers: Sequence[str]) -> ActivationStats: ...
def profile_sensitivity(model: Any, dataset: CalibrationData, *, ranks: Sequence[int],
                        config: ProfileConfig) -> SensitivityReport: ...

# tensorcompact.optimizer
def build_plan(report: SensitivityReport, *, target: TargetSpec, objective: Objective,
               profile: HardwareProfile, seed: int) -> CompressionPlan: ...
def pareto_front(candidates: Sequence[Candidate], objectives: Sequence[str]) -> list[Candidate]: ...

# tensorcompact.surgeon
def inspect_model(model_ref: str | Path) -> ModelReport: ...
def compress_model(model_ref: str | Path, plan: CompressionPlan, *,
                   out: Path, budget: MemoryBudget, in_place: bool = False) -> CompressionResult: ...

# tensorcompact.serialization
def save_compressed_model(model: Any, out: Path, manifest: Manifest) -> None: ...
def load_compressed_model(path: Path, *, verify: bool = True) -> LoadedModel: ...
def verify_model_integrity(path: Path) -> IntegrityReport: ...

# tensorcompact.healing
def heal(model_ref: Path, teacher_ref: Path, data: CalibrationData, *,
         config: HealingConfig, out: Path) -> HealingResult: ...

# tensorcompact.quantizer
def quantize(model_ref: Path, policy: PrecisionPolicy, *, out: Path) -> QuantizationResult: ...

# tensorcompact.benchmarks
def evaluate(model_ref: Path, dataset: Path, *, config: EvalConfig) -> EvaluationResult: ...
def benchmark_pair(original: Path, compressed: Path, *, config: BenchConfig) -> BenchmarkReport: ...

# tensorcompact.runtime
def load_runtime(path: Path, *, device_policy: DevicePolicy) -> RuntimeModel: ...
def generate(model: RuntimeModel, prompts: Sequence[str], *, config: GenerationConfig) -> GenerationOutput: ...
```

**Contract rules for the SDK:** every function validates its inputs, raises only `TensorCompactError` subclasses, records provenance, and never performs network I/O implicitly.

### 7.2 Configuration schema (`CompressionConfig`, Pydantic v2, `extra="forbid"`)

| Field | Type | Default | Constraint |
| :--- | :--- | :--- | :--- |
| `seed` | `int` | `0` | `>= 0` |
| `model.path` | `Path` | — | must exist, must be a directory |
| `tensorization.orders` | `tuple[int, ...]` | `(2, 3, 4)` | each `>= 2` |
| `tensorization.alignment` | `int` | `1` | power of two, `>= 1` |
| `tensorization.max_padding_overhead` | `float` | `0.05` | `0 ≤ x ≤ 1` |
| `rank.policy` | `Literal["fixed","energy","tolerance","budget"]` | `"energy"` | — |
| `rank.max_rank` | `int` | `64` | `>= 1` |
| `rank.energy` | `float` | `0.99` | `0 < x ≤ 1` |
| `activation_aware.enabled` | `bool` | `true` | — |
| `activation_aware.regularization` | `float` | `1e-5` | `> 0` |
| `activation_aware.variant` | `Literal["retensorize","absorb"]` | `"retensorize"` | — |
| `dtype` | `Literal["float32","float64","bfloat16","float16"]` | `"float32"` | — |
| `backend` | `Literal["auto","eager","compile","triton","cuda"]` | `"auto"` | — |
| `budget.max_vram_gb` | `float \| None` | `None` | `> 0` |
| `budget.max_ram_gb` | `float \| None` | `None` | `> 0` |
| `offline` | `bool` | `true` | — |

### 7.3 `compression_plan.yaml` schema

```yaml
format: tensorcompact-plan
format_version: "1.0"
plan_id: "a3f9c2e1"                 # deterministic hash of inputs
created_with: { tensorcompact: "0.1.0", torch: "2.9.0" }
seed: 0

target:
  parameter_reduction: 0.60
  max_perplexity_delta: 0.15
  max_vram_gb: 12.0
  objective: balanced               # quality|compression|speed|memory|balanced

backend: { preferred: eager, allow_substitution: false }

layers:
  - name: "model.layers.0.self_attn.q_proj"
    action: compress                # compress|skip
    reason: null                    # required when action == skip
    method: activation_aware_mpo
    tensorization: { order: 2, in_shape: [64, 64], out_shape: [4, 8], padded_in: 4096, padded_out: 1024 }
    rank: { policy: fixed, internal_ranks: [0], max_rank: 8 }
    precision: { storage: bf16, accumulation: fp32 }
    estimates:
      params: 32768
      weighted_error: 0.0412
      peak_temp_bytes: 73400320
      latency_ms: 0.84

summary:
  parameter_reduction: 0.61
  serialized_size_reduction: 0.58
  skipped_layers: ["model.layers.0.self_attn.o_proj"]
  binding_constraint: max_perplexity_delta

provenance:
  sensitivity_report_sha256: "…"
  algorithm: greedy-marginal-error-v1
  candidate_count: 1240
  software: { python: "3.12.16", torch: "2.9.0", numpy: "2.x" }
  hardware_fingerprint: "…"
```

### 7.4 Compressed artifact manifest (v1.0)

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `format` | `"tensorcompact-mpo"` | yes | literal, validated |
| `format_version` | `"1.0"` | yes | semver, checked |
| `model_architecture` | `str` | yes | adapter id, e.g. `qwen2` |
| `source_model_hash` | hex string | yes | SHA-256 over source tensor digests |
| `compression_method` | `str` | yes | e.g. `activation_aware_mpo` |
| `layers` | `map[str, LayerRecord]` | yes | per-layer tensors, action, reason |
| `tensor_shapes` | `map[str, [int,...]]` | yes | logical source shape per layer |
| `padding_metadata` | `map[str, PaddingRecord]` | yes | logical vs padded dims, strategy id |
| `rank_configuration` | `map[str, RankRecord]` | yes | policy + realized ranks |
| `precision_policy` | `map[str, PrecisionRecord]` | yes | storage dtype, quantization params |
| `quantization` | `map[str, QuantRecord] \| null` | no | bits, group size, scheme, scales digest |
| `fusion_metadata` | `list[FusionRecord]` | no | required when `variant=absorb` |
| `software_versions` | `map[str, str]` | yes | python/torch/numpy/[cuda] |
| `hardware_profile` | `HardwareProfile` | yes | embedded snapshot |
| `provenance` | `map[str, str]` | yes | run id, timestamps, dataset hashes, seed |
| `tensor_files` | `map[str, {sha256, bytes}]` | yes | integrity anchors |

`schemas/manifest.v1.schema.json` (JSON Schema 2020-12) is generated from the Pydantic model and is the authority for `AC-111`.

### 7.5 Report schemas

- `sensitivity_report.json`: `{schema_version, model: {id, revision, hash}, dataset: {path, sha256, samples}, seed, baseline: {perplexity, tokens}, curves: [{layer, projection, source_shape, probes: [{rank, delta_ppl, kl, weighted_error}]}], config, software, hardware}`.
- `benchmark_results.json`: `{schema_version, run_id, hardware_fingerprint, models: {original: SizeMetrics, compressed: SizeMetrics}, quality: {...}, latency: {prefill_ms: Stats, decode_ms_per_token: Stats}, memory: {weights_bytes, kv_cache_bytes, peak_vram, peak_ram}, raw_samples: {...}, environment, limitations}` where `Stats = {n, warmup, median, p90, std, samples[]}`.

### 7.6 CLI contract

| Command | Key options | Exit codes |
| :--- | :--- | :--- |
| `doctor` | `--json`, `--offline` | 0, 2 |
| `inspect` | `--model PATH`, `--json` | 0, 2, 5 |
| `profile` | `--model PATH`, `--calib PATH`, `--ranks 4,8,16`, `--out PATH`, `--resume` | 0, 2, 5, 6 |
| `plan` | `--sensitivity PATH`, `--target-reduction F`, `--objective …`, `--out PATH` | 0, 2, 4 |
| `compress` | `--model PATH`, `--plan PATH`, `--out PATH`, `--dry-run`, `--budget-ram-gb F` | 0, 2, 4, 6 |
| `heal` | `--model PATH`, `--teacher PATH`, `--data PATH`, `--out PATH`, `--resume` | 0, 2, 4, 5, 6 |
| `quantize` | `--model PATH`, `--policy PATH`, `--out PATH` | 0, 2, 5 |
| `evaluate` | `--model PATH`, `--dataset PATH`, `--out PATH` | 0, 2, 5 |
| `bench` | `--original PATH`, `--compressed PATH`, `--out DIR` | 0, 2, 4 |
| `compare` | `--runs DIR`, `--allow-cross-hardware` | 0, 2 |
| `resume` | `--run-id ID`, `--workdir DIR` | 0, 2, 3 |
| `verify` | `--model PATH`, `--json` | 0, 2, 3 |
| `serve` | `--model PATH`, `--host 127.0.0.1`, `--port`, `--token` | 0, 2, 3, 5 |
| `version` | `--json` | 0 |

Global options on every command: `--config`, `--seed`, `--offline/--online`, `--log-level`, `--log-format {text,json}`, `--workdir`, `--debug`, `--non-interactive`.

---

## 8. NON-FUNCTIONAL REQUIREMENTS

| ID | Requirement | Verification |
| :--- | :--- | :--- |
| NFR-01 | Core math must run on CPU-only machines; no CUDA requirement for the mathematical pipeline | CI CPU job (`AC-201`) |
| NFR-02 | Public API does not import optional deps (`transformers`, `triton`, `bitsandbytes`) at import time | `AC-200`, import-graph test |
| NFR-03 | All error messages contain a remediation hint | `AC-003` + review |
| NFR-04 | Every long operation is resumable and leaves no partial artifact | `AC-107`, `AC-125` |
| NFR-05 | No silent fallbacks: substitution is always recorded in the result object | `AC-071`, `AC-133` |
| NFR-06 | Memory estimates are conservative by default (`safety_factor ≥ 1.15`) | `AC-013` |
| NFR-07 | Logs are structured and contain no credentials or absolute home paths by default | `AC-185` |
| NFR-08 | Deterministic output for identical inputs, seed, hardware and library versions | `AC-024`, `AC-090`, `AC-151` |
| NFR-09 | Test suite (non-GPU, non-slow) completes in under 5 minutes on an 8-core CPU | CI timing log |
| NFR-10 | Documentation describes only implemented behaviour; unsupported = explicitly unsupported | `AC-203` |

---

## 9. COMPATIBILITY & HARDWARE MATRIX

### 9.1 Supported environment (v1.0)

| Component | Supported | Notes |
| :--- | :--- | :--- |
| Python | `3.11`, `3.12` | `3.13+` untested → `requires-python = ">=3.11,<3.13"` |
| PyTorch | `>=2.9,<3` | CPU + CUDA wheels; fp64 required for reference tests |
| OS | Linux x86_64 | tested; other POSIX best-effort |
| GPU | NVIDIA, compute capability ≥ 7.0 | Triton requires ≥ 7.0; bf16 requires ≥ 8.0 |
| Disk | ≥ 3× model size recommended for compression | measured during `doctor` |

### 9.2 Architecture adapter support matrix

| Family | Adapter status | Eligible projections | Verified by |
| :--- | :--- | :--- | :--- |
| Llama (MHA) | **Planned** — Phase 4 | q,k,v,o,gate,up,down | `AC-081` fixture |
| Qwen2 / Qwen2.5 (GQA) | **Planned** — Phase 4 | same | `AC-081`, `AC-103` |
| Mistral (GQA) | **Planned** — Phase 4 | same | `AC-081` fixture |
| Phi-3 (MHA/GQA variants) | **Planned** — Phase 4 | same | `AC-081` fixture |
| Any other decoder | Unsupported until an adapter + test exists | — | `AC-105` |

### 9.3 Reference hardware for recorded benchmarks (development host, Phase 0)

| Item | Value |
| :--- | :--- |
| CPU | 8 logical cores, x86_64 (Kali Linux, kernel 7.1.5) |
| RAM | 15 GiB total, ~11 GiB available at contract time |
| GPU | **None detected** (`nvidia-smi` absent, `torch.cuda.is_available()` → not testable: torch not yet installed) |
| Disk | 417 GiB free on the workspace volume |
| Python | 3.12.16 (via `uv`), system default 3.14.10 unsupported by the pin |

**Consequences (recorded honestly, not hidden):**
- All `[H]` (CUDA/Triton) acceptance criteria **cannot be verified on this host**. They must be marked `[B] BE BLOCKED` with reason `hardware:cuda_unavailable` until a GPU host runs CI.
- The largest *feasible* real-model validation on this host is a **≤ 1B parameter model in fp32/bf16** (Qwen2.5-0.5B ≈ 1–2 GB weights). Compression of 7B+ models (≥ 28 GB fp32) is **out of reach here** and must not be claimed.
- Performance claims (`[P]`) recorded on this host are CPU-only and must be labelled as such.

---

## 10. ENGINEERING TARGETS (NOT GUARANTEES)

These are research targets to be **measured and reported**, never promised in documentation as achieved.

| Target | Aspirational value | Measurement |
| :--- | :--- | :--- |
| Parameter reduction on eligible projections | 40–70% | `benchmark_results.json` |
| Serialized size reduction (with bf16 + int8 dense) | 50–75% | same |
| Perplexity degradation after compression + healing | ≤ 5% relative | same |
| Compression wall-clock for ≤ 1B model on 8-core CPU | ≤ 4 h | run record |
| Peak RAM during compression of ≤ 1B model | ≤ 12 GiB | run record |
| MPO inference latency vs dense | **measured, may be worse** | `AC-076` |
| User-visible quality recovery from healing | ≥ 60% of lost ΔPPL recovered | `healing_result.json` |

If a target is missed, the report states the measured value and the shortfall. A missed target is a finding, not a failure of the contract.

---

## 11. OPEN RESEARCH QUESTIONS

Recorded so they are not silently "solved" by assumption. Each is tracked as an ADR when resolved.

1. **RQ-01:** For a fixed TT-rank vector, is there a provably better activation-aware projection than the whitened TT-SVD heuristic? (DMRG/ALS variants exist; optimality is not established. Phase 1 explores `V-A`/`V-B` empirically only.)
2. **RQ-02:** Does absorbing `L⁻¹` into the adjacent layer (`V-B`) measurably beat re-tensorisation (`V-A`) at equal parameter budget? Must be measured per layer family.
3. **RQ-03:** Which tensorisation order actually wins per projection in practice? The shape optimiser proposes; only measurement decides. Priors from the CompactifAI paper (d=2/3) are hypotheses, not facts.
4. **RQ-04:** Can MPO forward be made latency-competitive on CPU via cache-blocked contraction? Unknown; requires measurement before any claim.
5. **RQ-05:** Is per-layer rank allocation better solved by greedy marginal error or by a small search? Phase 3 ships greedy first (transparent baseline), then compares.
6. **RQ-06:** How much of the quality loss is recoverable by healing at fixed compute? Depends on the model; must be measured per family.
7. **RQ-07:** Do hybrid quantization policies interact destructively with MPO cores? Measured in Phase 5; default excludes cores.

---

## 12. ASSUMPTIONS & LIMITATIONS REGISTRY

| ID | Assumption / Limitation | Impact if wrong |
| :--- | :--- | :--- |
| A-01 | Decoder-only transformer projections are the only compression targets | Encoder/vision models unsupported |
| A-02 | Calibration activations are representative of deployment traffic | Weighted decomposition gains vanish |
| A-03 | `H = E[xxᵀ] + λI` is a sufficient second-order proxy for output error | Third/fourth-order effects unmodeled |
| A-04 | TT-SVD on a *permuted* tensor is a valid MPO construction | Any deviation breaks reconstruction tests |
| A-05 | Padding zeros are mathematically neutral in the forward path | Padding would introduce bias (it does not, by §6.7) |
| A-06 | safetensors + JSON is a complete artifact format | Loss of exotic dtypes/metadata |
| A-07 | CPU-only development host cannot validate GPU paths | `[H]` ACs stay blocked here |
| A-08 | Real-model validation limited to ≤ 1B params on this host | Larger-model claims unsupported |
| A-09 | Library-version changes may alter bit-level output | Bit-identical reproduction only within a pinned environment |
| A-10 | Teacher/student must share a tokenizer | Distillation across tokenizers unsupported |

---

## 13. CHANGE CONTROL

- Any change to §6 (mathematics), §7 (interfaces) or an `AC-XX` requires: an ADR in `docs/decisions/`, an update to `.factory/TASKS.md`, and a re-run of `scripts/validate_contracts.py`.
- Silently editing an approved AC is a contract violation. ACs may be *added*; removal requires an ADR justifying why the capability is dropped.
