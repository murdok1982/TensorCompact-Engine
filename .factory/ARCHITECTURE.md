# SYSTEM ARCHITECTURE & DESIGN SYSTEM BLUEPRINT

- **Project Name:** TensorCompact-Engine
- **Architecture Status:** `DRAFT` (Phase 0 baseline — locked for Phase 1 planning, not yet exercised by code)
- **Primary Runtime & Stack:** Python 3.11/3.12 · PyTorch 2.x (`>=2.9,<3`) · Pydantic v2 · Typer · Safetensors · NumPy · optional Triton / bitsandbytes / Transformers
- **Last Updated By:** `@architect` (2026-12-01)
- **Governing spec:** `.factory/SPEC.md` (normative for all mathematics and interfaces)

---

## 1. TECH STACK & PINNED DEPENDENCIES

| Layer | Technology / Package | Version | Purpose & Architectural Justification |
| :--- | :--- | :--- | :--- |
| **Numerical core** | `torch` | `>=2.9,<3` | Single tensor/autograd substrate for decomposition **and** inference. Avoids a NumPy↔Torch conversion boundary in the hot path. Requires `linalg.svd`, `cholesky`, `solve_triangular`, `einsum`, `torch.compile`. |
| **Reference linear algebra** | `numpy` | `>=1.26,<3` | Type/rng interop, small analytical fixtures, reference checks where a NumPy path is clearer than Torch. Not used for autograd. |
| **Tensor storage** | `safetensors` | `>=0.5.3,<1` | Memory-mapped, zero-code-execution serialization. Mandatory security boundary (`SPEC §7.4`, `SECURITY_AUDIT §2.4`). |
| **Schema validation** | `pydantic` | `>=2.9,<3` | `extra="forbid"` configs, JSON-Schema generation for manifests/plans/reports. One validation library instead of hand-written checkers. |
| **CLI** | `typer` | `>=0.15,<1` | Thin declarative commands over the SDK, native `--help`, exit codes. |
| **Terminal rendering** | `rich` | `>=13.7,<15` | Tables, progress with real counts, `NO_COLOR` compliance. Replaces ad-hoc ANSI formatting. |
| **Config files** | `PyYAML` | `>=6.0.3,<7` | Human-authored plans/configs. **`safe_load` only** (§6). |
| **Resource probing** | `psutil` | `>=6.0,<8` | Peak RSS, available RAM, physical core count, disk free. No shelling out to `free`/`lscpu`. |
| **HF integration** *(extra `hf`)* | `transformers` | `>=4.57,<6` | Model/tokenizer loading, decoder block discovery. Optional so the math core installs without it (`NFR-02`). |
| **GPU kernels** *(extra `gpu`)* | `triton` | `>=3.5,<4` | Optional specialised contraction kernels. Never required for correctness. |
| **Quant kernels** *(extra `bnb`)* | `bitsandbytes` | `>=0.45,<1` | Native NF4/INT4 kernels when present; pure-Torch reference fallback is labelled as such. |
| **Reference checks** *(extra `reference`)* | `scipy` | `>=1.14,<2` | Independent `svd`/`eigh` for numerical validation. **Never** on the production path. |
| **Testing & QA** | `pytest`, `pytest-cov`, `hypothesis`, `ruff`, `mypy`, `pip-audit` | pinned in `pyproject.toml` | Property-based numerics, strict typing, security linting, dependency audit. |

**Dependency policy.** A dependency is admitted only if it removes ≥ 200 lines of error-prone code, has no transitive native requirement outside Linux, and cannot be replaced by the stdlib. Optional capabilities live in extras and are probed at runtime through `hardware/backend_capabilities.py`.

---

## 2. DIRECTORY & MODULE TOPOLOGY

> **Rule for `@builder`:** Creating a file outside this tree without first updating this section is a contract violation. Every file listed here is owned by exactly one task in `.factory/TASKS.md`.

```text
TensorCompact-Engine/
├── .factory/                       # Contracts (SPEC, ARCHITECTURE, TASKS, AGENTS, SECURITY_AUDIT, CONTRACT_VALIDATION)
├── docs/
│   ├── research/                   # Paper notes: CompactifAI, TT-SVD, ASVD, quantization
│   ├── architecture/               # Determinism, memory model, backend notes
│   ├── mathematical-foundations/   # Derivations, error bounds, proofs
│   ├── benchmarking/               # Protocol + recorded results
│   └── decisions/                  # ADR-001 … ADR-NNN
├── src/tensorcompact/
│   ├── __init__.py                 # Public version + lazily re-exported SDK surface
│   ├── cli.py                      # Typer app; thin orchestration over the SDK (13 commands)
│   ├── core/
│   │   ├── config.py               # Pydantic config tree (extra="forbid")
│   │   ├── errors.py               # TensorCompactError taxonomy + exit-code mapping
│   │   ├── types.py                # Protocols, dataclasses, enums (RankPolicy, Backend…)
│   │   ├── logging.py              # Structured logging (text/json), secret redaction hooks
│   │   ├── render.py               # Terminal design tokens, tables, progress, empty/error views
│   │   ├── determinism.py          # Seed derivation, deterministic-algorithm toggles
│   │   ├── provenance.py           # SHA-256 helpers, artifact/environment fingerprints
│   │   ├── registry.py             # Generic typed registry (adapters, backends, decomposers)
│   │   ├── io.py                   # Safe path resolution, atomic write, temp dirs
│   │   └── cache.py                # Config-hash keyed on-disk cache with invalidation rules
│   ├── security/
│   │   ├── paths.py                # Traversal/symlink containment, artifact-root jail
│   │   ├── offline_guard.py        # Socket guard installed for --offline
│   │   ├── validators.py           # Manifest/JSON hard limits, non-finite rejection
│   │   └── redaction.py            # Path/credential redaction for logs & reports
│   ├── hardware/
│   │   ├── hardware_profile.py     # Pydantic model + hardware_profile.json writer
│   │   ├── hardware_detector.py    # CPU/RAM/disk/CUDA discovery
│   │   ├── gpu_profiler.py         # VRAM, arch, capability, peak-memory helpers
│   │   ├── memory_estimator.py     # Analytic estimates + pre-flight assertions
│   │   └── backend_capabilities.py # eager/compile/triton/cuda/bnb probes with reasons
│   ├── math/
│   │   ├── tensorize.py            # reshape→permute→crop/copy utilities; padding metadata
│   │   ├── shape_optimizer.py      # Candidate enumeration + cost ranking
│   │   ├── numerics.py             # Safe linalg wrappers, finiteness checks, dtype policy
│   │   ├── svd_decomposer.py       # Sequential TT-SVD/MPO with rank policies & canonical forms
│   │   ├── covariance.py           # Streaming/batched E[xxᵀ], regularisation, Cholesky/eigh
│   │   ├── activation_aware.py     # Weighted decomposition (V-A retensorize, V-B absorb)
│   │   ├── mpo_linear.py           # MPOLinear nn.Module (no dense reconstruction in forward)
│   │   ├── contraction_engine.py   # Backend registry + contraction-path selection (compression side)
│   │   ├── metrics.py              # Relative/Frobenius/weighted error, KL, PPL
│   │   └── decomposers/
│   │       ├── base.py             # Decomposer protocol + DecompositionResult
│   │       ├── exact_svd.py        # Full SVD baseline
│   │       ├── truncated_svd.py    # Rank-r SVD baseline
│   │       ├── randomized_svd.py   # Halko-Martinsson-Tropp
│   │       ├── iterative_svd.py    # Power-iteration refinement
│   │       ├── low_rank.py         # Generic matrix low-rank factorization
│   │       ├── tt_svd.py           # TT-SVD adapter
│   │       └── activation_mpo.py   # Activation-aware adapter
│   ├── profiler/
│   │   ├── layer_hooks.py          # Forward hooks with guaranteed cleanup
│   │   ├── activation_collector.py # Per-layer statistics, streaming accumulators
│   │   ├── calibration.py          # JSONL/text loaders, deterministic sampling
│   │   ├── evaluation.py           # Perplexity / KL / NLL evaluation
│   │   ├── sensitivity.py          # Rank-grid probing, resumable sweeps
│   │   └── sensitivity_report.py   # Schema + writer/reader
│   ├── optimizer/
│   │   ├── cost_model.py           # Params / FLOPs / peak temp / latency model
│   │   ├── budget_allocator.py     # Constraint-satisfying per-layer allocation
│   │   ├── pareto_optimizer.py     # Non-dominated frontier
│   │   ├── compression_search.py   # Greedy → local-search candidate generation
│   │   ├── policy_engine.py        # quality/compression/speed/memory/balanced profiles
│   │   └── plan.py                 # CompressionPlan model + YAML (de)serialisation
│   ├── surgeon/
│   │   ├── architecture_registry.py# Adapter registry keyed by config class name
│   │   ├── layer_adapters.py       # Llama/Qwen2/Mistral/Phi adapters
│   │   ├── model_inspector.py      # Structural report, eligibility, memory pre-check
│   │   ├── model_surgeon.py        # Layer replacement + atomic artifact write
│   │   ├── streaming.py            # One-layer/one-block decomposition pipeline
│   │   └── block_offloader.py      # CPU/GPU block scheduling under a budget
│   ├── serialization/
│   │   ├── manifest.py             # Manifest v1 model + JSON-Schema generation
│   │   ├── integrity.py            # SHA-256 file/tensor digests, verification
│   │   ├── serializer.py           # safetensors writer + manifest
│   │   ├── loader.py               # Fail-closed reader (schema → integrity → shapes)
│   │   └── format_migrations.py    # Version migration registry
│   ├── healing/
│   │   ├── distillation.py         # SFT / logit KL / top-k / representation objectives
│   │   ├── teacher_cache.py        # Disk-backed teacher logits with invalidation
│   │   ├── training_scheduler.py   # AdamW, cosine, accumulation, early stopping
│   │   ├── checkpoint_manager.py   # Atomic checkpoints incl. RNG/optimizer/scheduler
│   │   ├── healer.py               # Orchestration + model-selection policy
│   │   └── recovery.py             # Resume/interrupted-run recovery
│   ├── quantizer/
│   │   ├── group_quantization.py   # Affine/symmetric group-wise reference implementation
│   │   ├── nf4.py                  # NF4 codebook + block scaling (reference path)
│   │   ├── quantization_registry.py# Backend registry (torch-reference / bitsandbytes)
│   │   ├── hybrid_quant.py         # Policy application across layers
│   │   └── quantization_validation.py # Error measurement (weight + activation space)
│   ├── runtime/
│   │   ├── execution_engine.py     # Dense + MPO + mixed module execution
│   │   ├── contraction_engine.py   # Runtime contraction paths (chunked, memory-bounded)
│   │   ├── kernel_registry.py      # Triton/CUDA kernel registration & fallback rules
│   │   ├── memory_manager.py       # Budgeted allocation guard
│   │   ├── device_scheduler.py     # Layer→device placement policy
│   │   ├── cache_manager.py        # KV cache (+ optional logits cache) accounting
│   │   ├── graph_executor.py       # Forward graph orchestration, prefill/decode split
│   │   └── generation_engine.py    # Sampling, batching, stop handling
│   ├── experiments/
│   │   ├── experiment_tracker.py   # Run ids, run dirs, lifecycle
│   │   ├── results_store.py        # Append-only metric store
│   │   ├── config_registry.py      # Content-addressed config snapshots
│   │   ├── reproducibility.py      # Environment fingerprint + determinism record
│   │   └── pareto_analyzer.py      # Cross-run trade-off analysis
│   ├── benchmarks/
│   │   ├── statistics.py           # Warmup, median/p90/std, CUDA sync
│   │   ├── metrics.py              # Size/memory/latency/quality metric definitions
│   │   ├── quality.py              # Offline dataset evaluation
│   │   ├── harness.py              # Benchmark orchestration & raw sample retention
│   │   └── report.py               # benchmark_report.md + benchmark_results.json
│   └── integrations/
│       ├── transformers_adapter.py # Loading with trust_remote_code=False, no network
│       ├── tokenizer.py            # Vocabulary hash / compatibility checks
│       └── datasets.py             # Local JSONL/text/tokenised datasets, offline-only
├── tests/{unit,numerical,integration,performance,security,fixtures}/
├── benchmarks/{datasets,configurations,reports}/
├── examples/
├── scripts/                        # validate_contracts.py, check_forbidden_apis.py, scan_secrets.sh
├── .github/workflows/ci.yml
├── pyproject.toml
├── README.md · LICENSE · CHANGELOG.md · SECURITY.md · CONTRIBUTING.md
```

---

## 3. DATA & ARTIFACT SCHEMA CONTRACTS

All persisted entities are Pydantic v2 models with `extra="forbid"`, explicit `schema_version`, and no tensors in metadata. Tensor payloads live **only** in safetensors.

### Entity: `HardwareProfile` (`hardware_profile.json`)

| Field | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `schema_version` | `str` | `"1.0"` | Migration anchor |
| `generated_at` | ISO-8601 `str` | UTC | Only non-deterministic field (`AC-011`) |
| `cpu.model` | `str \| null` | — | `null` + reason when undiscoverable |
| `cpu.physical_cores` / `logical_cores` | `int` | `≥ 1` | Never inferred from `nproc` alone if `psutil` disagrees |
| `memory.total_bytes` / `available_bytes` | `int` | `> 0` | **Available ≠ total** (`AC-014`) |
| `disk.workdir_free_bytes` | `int` | `≥ 0` | Measured on the target volume |
| `gpu[]` | `list[GpuInfo]` | may be empty | Empty list + `reason` = honest absence |
| `capabilities` | `map[str, {available, reason, version}]` | — | `torch.compile`, `triton`, `bnb`, `bf16`, `fp16` |

### Entity: `TensorShape` / `TensorizationCandidate`

| Field | Type | Constraints | Notes |
| :--- | :--- | :--- | :--- |
| `order` | `int` | `2..8` | `d` |
| `in_factors` / `out_factors` | `tuple[int, ...]` | `len == order`, `prod ≥ logical` | Padded physical dims |
| `padded_in` / `padded_out` | `int` | `≥ logical` | Stored in manifest |
| `padding_overhead` | `float` | `= (M'N')/(MN) - 1` | Exact, not estimated |
| `exact` | `bool` | — | `(M',N') == (M,N)` |
| `alignment_ok` | `bool` | — | vs configured alignment |
| `est_params` / `est_flops` / `est_peak_bytes` | `int` | `> 0` | From `cost_model` |
| `score` | `float` | — | Ranking value under the configured cost function |
| `reject_reason` | `str \| null` | — | Machine-readable code |

### Entity: `CompressionPlan` (`compression_plan.yaml`)

| Field | Type | Constraints | Notes |
| :--- | :--- | :--- | :--- |
| `format` / `format_version` | `str` | `tensorcompact-plan` / `"1.0"` | Literal validated |
| `plan_id` | hex `str` | 8–64 chars | Deterministic hash of inputs (`AC-090`) |
| `layers[]` | `LayerPlan` | ≥ 0 | One per eligible projection |
| `layers[].action` | enum | `compress`/`skip` | `skip` requires `reason` |
| `layers[].rank.internal_ranks` | `list[int]` | `0 ≤ r`, `r_0=r_d=0` | `0` denotes boundary |
| `summary.binding_constraint` | `str \| null` | — | Required when a constraint is active |
| `provenance` | `map` | non-empty | Algorithm, seed, versions, fingerprints |

### Entity: `Manifest` (`manifest.json`, `SPEC §7.4`)

| Field | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `format` / `format_version` | `str` | literals | Checked before anything is read |
| `layers` | `map[str, LayerRecord]` | names must be relative identifiers | Absolute paths rejected |
| `tensor_files` | `map[str, {sha256, bytes}]` | `sha256` = 64 hex | Only integrity anchor (`AC-112`) |
| `padding_metadata` | `map[str, PaddingRecord]` | required for padded layers | Prevents silent shape bugs |
| `quantization` | `map[str, QuantRecord] \| null` | — | Absent ⇒ no quantization |
| `fusion_metadata` | `list[FusionRecord]` | required if `variant=absorb` | Makes graph fusions explicit |
| `provenance` | `map[str, str]` | — | No secrets, no home paths |

### Entity: `ExperimentRecord` (`runs/<id>/`)

| Field | Type | Constraints | Notes |
| :--- | :--- | :--- | :--- |
| `run_id` | `str` | `YYYYMMDD-HHMMSS-<8hex>` | Collision-suffixed |
| `command` / `config_sha256` | `str` | — | Resume guard (`AC-152`) |
| `source_model_sha256` | `str` | 64 hex | Resume guard |
| `environment` | `EnvironmentFingerprint` | non-empty | `AC-154` |
| `metrics.json` | `map[str, float \| int]` | finite only | NaN/Inf rejected |
| `artifacts.sha256` | `map[str,str]` | — | Final artifact integrity |

---

## 4. SDK & CLI CONTRACTS

| Surface | Signature / Command | Inputs | Output | Exit / Error Codes |
| :--- | :--- | :--- | :--- | :--- |
| hardware | `detect_hardware(probe_backends=True)` | — | `HardwareProfile` | `tensorcompact.Error#E05xx` |
| hardware | `assert_resources_available(est, safety_factor=1.15)` | `ResourceEstimate` | `None` | `E0402 InsufficientResources` |
| math | `optimize_tensorization(M, N, …)` | dims + cost config | `TensorizationCandidate` | `E0301 NoFeasibleTensorization` |
| math | `tt_svd(W, shape, policy, canonical)` | tensor + policy | `MPOResult` | `E0302 NumericalError` |
| math | `activation_aware_mpo(W, covariance, …)` | tensor + H | `MPOResult` | `E0303 FactorisationError` |
| profiler | `profile_sensitivity(model, data, ranks, config)` | model + data | `SensitivityReport` | `E0501 EmptyDataset`, `E0302` |
| optimizer | `build_plan(report, target, objective, profile, seed)` | report + constraints | `CompressionPlan` | `E0401 InfeasiblePlan` |
| surgeon | `compress_model(model_ref, plan, out, budget, in_place=False)` | plan | `CompressionResult` | `E0601 UnsupportedArchitecture`, `E0402` |
| serialization | `save_compressed_model` / `load_compressed_model` / `verify_model_integrity` | artifact | `LoadedModel` / `IntegrityReport` | `E0701 IntegrityError`, `E0702 UnsafePath` |
| healing | `heal(model_ref, teacher_ref, data, config, out)` | config | `HealingResult` | `E0801 VocabularyMismatch`, `E0802 TeacherImmutableViolation` |
| quantizer | `quantize(model_ref, policy, out)` | policy | `QuantizationResult` | `E0901 BackendUnavailable` |
| runtime | `load_runtime(path, device_policy)` / `generate(model, prompts, config)` | artifact | `GenerationOutput` | `E1001 MemoryBudgetExceeded`, `E1002 DeviceUnavailable` |
| benchmarks | `evaluate(...)` / `benchmark_pair(...)` | datasets | `EvaluationResult` / `BenchmarkReport` | `E1101 DatasetUnavailable` |
| CLI | 13 commands (see `SPEC §7.6`) | flags | reports/artifacts | `0,2,3,4,5,6,130` |

**Contract invariants.** Every SDK function: (1) validates inputs before touching disk; (2) raises only `TensorCompactError` subclasses; (3) writes provenance on success; (4) performs no implicit network I/O; (5) is safe to call twice (idempotent) unless it is an explicitly-resumable long job.

---

## 5. CLI DESIGN SYSTEM (`@ui-artisan` CONTRACT)

- **Aesthetic Personality:** Precision instrumentation. A calibration console, not a dashboard. Monospace numerics, one accent colour, zero ornament.
- **Design tokens (`core/render.py`):**
  - `--bg-canvas: #0B0E14` | `--bg-surface: #141922` | `--bg-elevated: #1C2330`
  - `--border-subtle: #2A3242` | `--border-strong: #3D4759`
  - `--text-primary: #E6EAF2` | `--text-secondary: #A8B2C4` | `--text-muted: #6E7A90`
  - `--accent-primary: #4C8DFF` | `--accent-foreground: #0B0E14`
  - `--status-ok: #3FB950` | `--status-warn: #D29922` | `--status-danger: #F85149` | `--status-blocked: #A371F7`
- **Typography & Rhythm:** JetBrains Mono/Berkeley Mono for all numbers and identifiers; system sans for prose. 2-character grid in tables. Strict separation: one blank line between phases, never between table rows.
- **Mandatory component standards:**
  - Progress always carries counts, phase name, ETA and elapsed: `decompose 7/28 layers [#####-----] 25% · 03:12 elapsed`.
  - Every async/long view implements `render_loading()`, `render_empty(next_command)`, `render_error(what, why, fix, exit_code)`.
  - Status never depends on colour alone: textual `[OK] [WARN] [FAIL] [BLOCKED] [SKIP]` prefixes are mandatory (`NO_COLOR` safe).
  - Tables degrade to stacked key/value blocks below 100 columns; no metric is truncated.
  - `--log-format json` emits one JSON object per line with `ts`, `level`, `event`, `run_id`; human rendering is never mixed into JSON mode.

---

## 6. SECURITY & INFRASTRUCTURE HARDENING

- **Trust boundaries:** `[untrusted artifact dir]` → `loader` → `[validated in-memory model]` → `runtime`. Nothing crosses the boundary without schema validation, path containment and SHA-256 verification, in that order.
- **Artifact jail:** every path derived from a manifest is resolved with `Path.resolve(strict=False)` and asserted to be `is_relative_to(artifact_root)` **after** symlink resolution; `..`, absolute paths, and NUL bytes are rejected before I/O (`AC-113`, `AC-182`).
- **No code execution on load:** `trust_remote_code=False` is a hard-coded default with no CLI override; safetensors only; `torch.load` restricted to `weights_only=True` and only for *untrusted-legacy* paths that are rejected by default (`AC-114`, `AC-117`, `AC-186`).
- **Parser hardening:** YAML via `safe_load` only; JSON parsed with a max document size (default 16 MiB), duplicate-key rejection, and `parse_constant` rejecting `NaN`/`Infinity` (`AC-181`, `AC-183`).
- **Offline guard:** `--offline` (default for long jobs) installs a `socket.socket` wrapper that raises `OfflineViolationError` for any `connect`/`connect_ex`, except AF_UNIX to the local watchdog socket. Installed before model loading, not after (`AC-175`).
- **Error handling & logging:** central handler attaches `error.code`, `hint`, `run_id`; logs redact absolute home paths and any token-like string; stack traces only with `--debug` (`NFR-07`).
- **Temp files:** created under `<workdir>/.tmp/` with `0700`, files `0600`, and removed on failure via context managers (`AC-187`).
- **Atomicity:** artifacts are written into `<out>.tmp-<pid>/`, fsynced, then `os.replace`d into place; a crash can never leave a half-valid artifact (`AC-107`).

---

## 7. ARCHITECTURAL DECISION RECORDS (ADR) & CIRCUIT BREAKER LOG

> `@architect` registers here any structural change motivated by three consecutive failures in `TASKS.md`. Full ADR text lives in `docs/decisions/`.

- **ADR-001:** Torch-only numerical substrate (no NumPy in hot paths) — avoids dtype/device conversion bugs at the tensor boundary. `docs/decisions/ADR-001-torch-only-numerics.md`
- **ADR-002:** Interleaved (paired) tensorisation requires an explicit permute that copies memory — documented as a first-class memory cost, not a free reshape. `ADR-002`
- **ADR-003:** Rank policies are pluggable and error accounting is an identity (`Σ ε_k²`), not an estimate. `ADR-003`
- **ADR-004:** Activation-aware whitening is *exactly optimal* only for matrix ranks; the TT-rank case is an explicitly labelled heuristic with a measured regret. `ADR-004`
- **ADR-005:** MPO inference is not assumed faster than dense; the cost model exists to predict FLOPs/memory, and benchmarks must report regressions. `ADR-005`
- **ADR-006:** safetensors + JSON only; pickle is a refused format, not a "legacy option". `ADR-006`
- **ADR-007:** Optional GPU backends are extras with capability probes; absence never breaks the CPU pipeline. `ADR-007`
- **ADR-008:** Streaming/one-block-at-a-time processing is the default memory strategy, not an optimisation. `ADR-008`

---

## 8. COMPONENT ARCHITECTURE

### 8.1 System architecture

```mermaid
graph TB
  subgraph Entry
    CLI["cli.py<br/>13 commands"]
    SDK["Public SDK<br/>__init__ re-exports"]
  end

  subgraph Core
    CORE["core/<br/>config · errors · types<br/>io · provenance · render"]
    SEC["security/<br/>paths · offline_guard<br/>validators · redaction"]
  end

  subgraph Discovery
    HW["hardware/<br/>detector · capabilities<br/>memory_estimator"]
  end

  subgraph Mathematics
    MATH["math/<br/>tensorize · shape_optimizer<br/>svd_decomposer · covariance<br/>activation_aware · mpo_linear"]
    DEC["math/decomposers/<br/>svd · randomized · tt · act-mpo"]
    CTR["contraction_engine<br/>eager · compile · triton · cuda"]
  end

  subgraph Decision
    PROF["profiler/<br/>hooks · calibration<br/>sensitivity · evaluation"]
    OPT["optimizer/<br/>cost_model · allocator<br/>pareto · search · plan"]
  end

  subgraph Transformation
    SURG["surgeon/<br/>adapters · inspector<br/>replacement · offload"]
    HEAL["healing/<br/>distillation · teacher_cache<br/>scheduler · checkpoints"]
    QUANT["quantizer/<br/>group int · nf4 · policy"]
  end

  subgraph Delivery
    SER["serialization/<br/>manifest · integrity<br/>serializer · loader"]
    RT["runtime/<br/>execution · generation<br/>kv cache · device scheduler"]
  end

  subgraph Evidence
    EXP["experiments/<br/>tracker · store<br/>reproducibility"]
    BENCH["benchmarks/<br/>harness · statistics<br/>report"]
  end

  CLI --> SDK
  SDK --> HW
  SDK --> PROF
  SDK --> OPT
  SDK --> SURG
  SDK --> HEAL
  SDK --> QUANT
  SDK --> RT
  SDK --> BENCH
  CORE --> SEC

  HW --> CORE
  MATH --> CORE
  DEC --> MATH
  CTR --> MATH
  PROF --> MATH
  PROF --> HW
  OPT --> MATH
  OPT --> PROF
  SURG --> MATH
  SURG --> OPT
  SURG --> HW
  HEAL --> SURG
  HEAL --> MATH
  QUANT --> MATH
  SER --> MATH
  SER --> SEC
  RT --> MATH
  RT --> HW
  RT --> SER
  EXP --> CORE
  BENCH --> RT
  BENCH --> EXP
  BENCH --> HW
```

**Import law (enforced by `tests/unit/test_import_graph.py`, `AC-146`).** The graph above is a DAG. Notably: `runtime` never imports `surgeon`/`optimizer`/`healing`/`serialization.loader`; `math` never imports `profiler`/`optimizer`; nothing in `src/tensorcompact` imports `requests`/`httpx`/`aiohttp`/`urllib.request` (`AC-180`).

### 8.2 Compression pipeline

```mermaid
sequenceDiagram
  autonumber
  participant U as Operator (CLI)
  participant HW as hardware
  participant IN as surgeon.inspect
  participant PR as profiler
  participant OP as optimizer
  participant SU as surgeon
  participant MX as math
  participant SR as serialization
  participant EX as experiments

  U->>HW: doctor / detect_hardware()
  HW-->>U: HardwareProfile (capabilities + reasons)
  U->>IN: inspect_model(path)
  IN-->>U: ModelReport (eligible layers, sizes, risks)
  IN->>HW: assert_resources_available(estimate)
  alt resources insufficient
    HW-->>U: InsufficientResourcesError (binding resource, deficit)
  end
  U->>PR: profile_sensitivity(model, calib, ranks)
  PR->>PR: hooks on q,k,v,o,gate,up,down
  PR-->>EX: sensitivity_report.json (+ dataset sha256, seed)
  U->>OP: build_plan(report, target, objective)
  OP->>OP: candidate generation → cost model → constraints → Pareto
  OP-->>U: compression_plan.yaml (deterministic, plan_id)
  U->>SU: compress_model(model, plan, out, budget)
  loop per block (streamed, one at a time)
    SU->>MX: optimize_tensorization(M, N)
    MX-->>SU: TensorShape (+padding, costs)
    SU->>MX: activation_aware_mpo / tt_svd
    MX-->>SU: MPO cores (+errors, ranks)
    SU->>SU: replace layer → MPOLinear
    SU->>HW: release block memory
  end
  SU->>SR: save_compressed_model (atomic, hashed)
  SR-->>U: artifact + manifest + integrity report
  U->>EX: run record (config, env, metrics, hashes)
```

### 8.3 Healing pipeline

```mermaid
sequenceDiagram
  autonumber
  participant U as Operator
  participant HE as healer
  participant TC as teacher_cache
  participant DS as distillation
  participant SC as scheduler
  participant CK as checkpoint_manager

  U->>HE: heal(student, teacher, data, config)
  HE->>HE: verify teacher immutable (requires_grad=False, hash)
  HE->>HE: verify tokenizer vocabulary hash matches
  alt vocabulary mismatch
    HE-->>U: VocabularyMismatchError (no silent truncation)
  end
  HE->>TC: build_or_load_cache(teacher, data, T, top_k)
  alt cache valid
    TC-->>HE: cached logits (mmap)
  else cache invalid/missing
    TC->>TC: forward teacher (GPU/CPU/block-sequential) → shard to disk
  end
  loop epochs with early stopping
    HE->>DS: loss = α·T²·KL + (1-α)·CE
    DS-->>HE: loss, per-component values
    HE->>SC: step (accumulation, cosine, AMP w/ safe fallback)
    HE->>CK: periodic atomic checkpoint (model+optim+sched+RNG+step)
    HE->>HE: validate → best-checkpoint selection
  end
  HE-->>U: HealingResult (best checkpoint, ΔPPL, improvement flag)
```

### 8.4 Inference runtime

```mermaid
graph LR
  subgraph Load
    L["loader.load_compressed_model<br/>schema → integrity → shapes"]
    M["Manifest v1.0"]
    L --> M
  end

  subgraph Plan
    DS["device_scheduler<br/>layer → device"]
    MM["memory_manager<br/>budget guard"]
    KR["kernel_registry<br/>backend + kernel choice"]
  end

  subgraph Execute
    GE["graph_executor"]
    PF["prefill<br/>(full prompt)"]
    DC["decode<br/>(1 token/step)"]
    KV["cache_manager<br/>KV bytes accounted"]
    GE --> PF
    GE --> DC
    PF --> KV
    DC --> KV
  end

  subgraph Layers
    DENSE["nn.Linear (dense)"]
    MPO["MPOLinear<br/>chunked contraction<br/>no dense reconstruction"]
  end

  subgraph Output
    GEN["generation_engine<br/>sampling · batching · stops"]
    MET["instrumentation<br/>latency · peak memory"]
  end

  L --> DS --> MM --> KR --> GE
  GE --> DENSE
  GE --> MPO
  GE --> GEN
  GEN --> MET
```

### 8.5 Model lifecycle state machine

```mermaid
stateDiagram-v2
  [*] --> DISCOVERED: inspect_model
  DISCOVERED --> PROFILED: profile (sensitivity_report)
  DISCOVERED --> BLOCKED: unsupported architecture
  PROFILED --> PLANNED: build_plan (feasible)
  PROFILED --> INFEASIBLE: constraints unsatisfiable
  PLANNED --> COMPRESSED: compress_model (atomic write)
  COMPRESSED --> HEALED: heal (best checkpoint)
  HEALED --> QUANTIZED: quantize (policy applied)
  COMPRESSED --> QUANTIZED: skip healing (explicit)
  QUANTIZED --> VERIFIED: verify (integrity + evaluation)
  HEALED --> VERIFIED
  COMPRESSED --> VERIFIED
  VERIFIED --> SERVED: serve
  COMPRESSED --> FAILED: numerical error / OOM
  HEALED --> FAILED: no improvement and policy=strict
  VERIFIED --> [*]
  FAILED --> [*]
```

**Invariant:** a state transition that writes artifacts is atomic; a transition that fails leaves the *previous* state's artifact untouched and valid.

---

## 9. TENSOR LAYOUT & MEMORY MODEL

### 9.1 Authoritative layouts

| Object | Shape | Layout rule |
| :--- | :--- | :--- |
| Dense weight | `(M, N)` | `contiguous`, C-order |
| Split tensor | `(m₁,…,m_d, n₁,…,n_d)` | `reshape` — **view**, no copy |
| Interleaved tensor | `(m₁,n₁,…,m_d,n_d)` ≡ `(p₁,…,p_d)` | `permute` — **copy** (documented cost) |
| MPO core `k` | `(r_{k−1}, m_k, n_k, r_k)` | C-order; `r_0 = r_d = 1` drops to 3-D in storage |
| Activations (runtime) | `(B, T, N)` | flattened to `(B·T, N)` per layer, restored after |
| Contraction accumulator | `(B·T, ∏_{j≤k} m_j, r_k)` | chunked over `B·T` when the budget demands |

### 9.2 Memory movement policy

1. **Decomposition** happens on the device where the layer currently lives; weights are moved CPU→GPU only if the estimated peak fits, otherwise they stay on CPU.
2. **Streaming is the default:** one block (or one layer) is materialised at a time (`ADR-008`). Peak RAM is bounded by `max over layers (dense bytes × workspace_factor) + accumulator`, and the factor is measured per decomposition order.
3. **Interleaved copy is unavoidable** (`ADR-002`); it is included in `est_peak_bytes` and in the pre-flight assertion. Skipping this estimate is a defect.
4. **Runtime contraction** flattens `(B,T)` and chunks it so the largest temporary is `≤ budget.temp_bytes`; chunk size is derived from the analytic peak formula in `SPEC §6.9`, not guessed.
5. **KV cache** is allocated once per generation, sized from the analytic formula, and accounted separately from weights (`AC-142`). It is never counted as a "model size" improvement.
6. **No hidden host↔device copies in `forward`:** all cores live on the layer's device; a mismatched-device input raises rather than silently transferring.
7. `torch.cuda.empty_cache()` is only called at explicit phase boundaries, never inside loops (it would destroy allocator reuse and distort benchmarks).

---

## 10. EXECUTION BACKEND ABSTRACTION

```python
class ContractionBackend(Protocol):
    name: Literal["eager", "compile", "triton", "cuda"]
    def is_available(self) -> Capability: ...          # .available, .reason, .version
    def contract(self, x: Tensor, cores: Sequence[Tensor], shape: TensorShape,
                 *, chunk_bytes: int | None) -> Tensor: ...
    def peak_working_bytes(self, batch: int, cores: Sequence[Tensor],
                           shape: TensorShape) -> int: ...
```

| Backend | Availability rule | Equivalence gate | Failure mode |
| :--- | :--- | :--- | :--- |
| `eager` | always | reference implementation | — |
| `compile` | `torch.compile` present **and** a smoke test compiles in < 120 s | `1e-5` vs eager (fp32) | reported `unavailable(reason=…)`, never silent |
| `triton` | CUDA device **and** Triton import **and** arch ≥ 7.0 | `1e-5` fp32 / `1e-3` bf16 | `BackendUnavailableError`, no CPU fallback |
| `cuda` | compiled extension present | `1e-5` | `BackendUnavailableError` |

**Selection algorithm:** enumerate available backends → for each, compute `(flops, peak_bytes)` from the cost model → filter by `budget.temp_bytes` and dtype support → rank by configured objective → if `strict`, require the top choice; else record `substituted_from` in the result. Kernel launch overhead is modelled as a per-call constant so that tiny tensors can prefer eager (`SPEC §6.9`).

---

## 11. FAILURE RECOVERY, ATOMICITY & CONCURRENCY

- **Atomic artifacts:** `<out>.tmp-<pid>-<rand>/` → write → fsync files + directory → `os.replace`. A crash leaves either nothing or a complete artifact.
- **Resumable jobs:** sensitivity sweeps, compression (per-block), healing (per-step), and benchmarks write `<workdir>/checkpoints/<stage>/<key>.json` where `key = sha256(config_hash ‖ source_hash ‖ stage_params)`. A mismatch raises `IncompatibleResumeError` rather than reusing stale data.
- **Partial-failure semantics:** a failed run records `status="failed"` with the error code and never publishes metrics it did not measure (`AC-164`).
- **Concurrency model:** single process, single writer. Threads are allowed only for I/O prefetch; the numerical path is single-threaded at the Python level (Torch uses its own pools). Registries are frozen after `configure_registry()`; mutable global state is forbidden.
- **Run-directory locking:** an advisory lock file prevents two processes writing the same run directory; contention produces a clear error, not silent corruption.
- **OOM policy:** pre-flight estimate → reserve headroom (`safety_factor ≥ 1.15`) → catch `torch.OutOfMemoryError` and translate to `MemoryBudgetExceededError` with the estimated vs. requested bytes, then abort cleanly after releasing blocks.

---

## 12. MODEL LIFECYCLE & ARTIFACT HANDOFF

| Stage | Producer | Artifact | Consumer | Validity requirement |
| :--- | :--- | :--- | :--- | :--- |
| Inspect | `surgeon.model_inspector` | `ModelReport` | operator, planner | read-only |
| Profile | `profiler` | `sensitivity_report.json` | optimizer | dataset hash + seed present |
| Plan | `optimizer.plan` | `compression_plan.yaml` | surgeon | `plan_id` reproducible |
| Compress | `surgeon` + `serialization` | safetensors + `manifest.json` | healing, runtime | integrity + schema |
| Heal | `healing` | updated artifact + `healing_result.json` | quantizer, runtime | teacher hash recorded |
| Quantize | `quantizer` | artifact + quant metadata | runtime | policy echo + error metrics |
| Verify | `serialization.verify` + `benchmarks` | `IntegrityReport` + reports | operator | 0 tampering |
| Serve | `runtime` | `GenerationOutput` | user | placement report |

Each handoff validates the *consumer's* preconditions before doing any work. There is no "trusted because we just produced it" path: `load_compressed_model` re-verifies hashes even for artifacts created in the same process (`AC-112`).

---

## 13. EXTENSION INTERFACES

| Extension point | Protocol / registry | Registration | Contract |
| :--- | :--- | :--- | :--- |
| Architecture adapter | `LayerAdapter` (`detect(config)`, `projections(model)`, `eligible(name)`) | `architecture_registry.register(name)` | must expose `q,k,v,o,gate,up,down` mapping; unsupported ⇒ raise, never guess |
| Decomposer | `Decomposer.fit(W, spec) -> DecompositionResult` | `decomposer_registry` | must fill every result field (`AC-040`) |
| Contraction backend | `ContractionBackend` protocol | `backend_registry` | must declare `Capability` and an equivalence tolerance |
| Quantization backend | `QuantBackend` (`quantize`, `dequantize`, `supports`) | `quantization_registry` | must report `reference_fallback` honestly |
| Dataset loader | `DatasetSource.iter_samples()` | `dataset_registry` | offline-only; deterministic order by seed |
| Report renderer | `ReportRenderer.render(result, fmt)` | `report_registry` | must include `Methodology` + `Limitations` |

Third-party extensions are loaded **only** via explicit `import path` configuration and are treated as trusted local code; they are never loaded from a model artifact (`SECURITY_AUDIT §2.4`).

---

## 14. DEPENDENCY RULES & FORBIDDEN EDGES

| Rule | Enforcement |
| :--- | :--- |
| `core` imports only stdlib + pydantic/typer helpers | import-graph test |
| `math` must not import `hardware`, `profiler`, `optimizer`, `surgeon`, `healing`, `runtime` | import-graph test |
| `runtime` must not import `surgeon`, `optimizer`, `healing`, `serialization.loader` | `AC-146` |
| `serialization` must not import `runtime` | import-graph test |
| No module may import `transformers`, `triton`, `bitsandbytes` at top level; only inside capability-guarded functions | `AC-200`, `NFR-02` |
| No `import requests/httpx/aiohttp/urllib.request` | `AC-180` |
| No `pickle`/`dill`/`marshal` imports (ruff banned-api) | `pyproject.toml` lint rule |
| No `torch.load(..., weights_only=False)` | `scripts/check_forbidden_apis.py` |

---

## 15. PHASE DEPENDENCY GRAPH

```mermaid
graph LR
  P0["Phase 0<br/>Contracts"] --> P1["Phase 1<br/>Tensor mathematics"]
  P1 --> P2["Phase 2<br/>MPOLinear + contraction"]
  P2 --> P3["Phase 3<br/>Profiling + optimizer"]
  P1 --> P3
  P3 --> P4["Phase 4<br/>Surgeon + serialization"]
  P2 --> P4
  P4 --> P5["Phase 5<br/>Healing + quantization"]
  P4 --> P6["Phase 6<br/>Runtime + CLI"]
  P5 --> P7["Phase 7<br/>Audit + release"]
  P6 --> P7
  P3 --> P7
```

Parallelism allowed inside a phase (independent tasks), never across a dependency edge. Phase 7 is a gate, not a feature phase: it repeats verification, security audit and documentation of everything above it.

---

## 16. CIRCUIT BREAKER LOG

| Task ID | Attempt | Failure Symptom / Stack Trace Summary | Root Cause & Architectural Fix (`@architect`) |
| :--- | :--- | :--- | :--- |
| — | — | — | — |
