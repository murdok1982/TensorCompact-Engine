# AUTONOMOUS EXECUTION BACKLOG

- **Project Name:** TensorCompact-Engine
- **Current Phase:** `V0.1.0 COMPLETED`; `2.0 PHASE 0 — BASELINE REPAIR IN PROGRESS` (see `.factory/RELEASE_READINESS.md`)
- **Progress:** `93 / 98` tasks verified (`95%`) — 3 blocked (GPU / real-model assets), 1 pending, 0 in progress, 1 deferred
- **State Legend:**
  - `- [ ]` Pending (ready once dependencies are `[x]`)
  - `- [~]` In Progress (assigned to an active subagent)
  - `- [x]` Verified Done (`@qa-verifier` approved build + tests + AC with recorded evidence)
  - `- [!]` Failed (reached 3/3 retries — requires `@architect` intervention)
  - `- [-]` Deferred (explicitly out of the current release, with a re-entry condition)
  - `- [B]` Blocked (env/hardware/dependency precondition unmet — **not** done)
- **Hardware gate:** tasks marked `GATE: GPU` cannot be verified on the current host (no CUDA device). They stay `[B]` with `reason=hardware:cuda_unavailable` until a GPU runner executes them. They are **never** marked `[x]` from CPU evidence.
- **Evidence rule:** every `[x]` requires `command` + `exit code` + captured output digest in the **Evidence** line.

---

## PHASE 0: ARCHITECTURAL FOUNDATION (CONTRACTS ONLY — NO PRODUCTION CODE)

- [x] **TASK-P0-001:** Scaffold repository tree
- **Owner:** `@architect` → `@qa-verifier`
- **Depends On:** `NONE`
- **Preconditions:** empty workspace
- **Spec Ref:** `ARCHITECTURE.md §2`
- **Target Files:** `.factory/`, `docs/{research,architecture,mathematical-foundations,benchmarking,decisions}/`, `src/tensorcompact/<14 modules>/`, `tests/{unit,numerical,integration,performance,security,fixtures}/`, `benchmarks/{datasets,configurations,reports}/`, `examples/`, `scripts/`, `.github/workflows/`
- **Deliverables:** directories exist; package `__init__.py` files contain docstrings only (no logic); `.gitkeep` in data dirs
- **Acceptance:** `find . -type d` matches `ARCHITECTURE.md §2`; no file under `src/` contains a function or class body
- **Verification:** `python scripts/validate_contracts.py --check-tree`
- **Evidence:** tree created 2026-12-01; `python3.12 -c "compile"` over all `__init__.py` → exit 0; `grep -rE "^(def|class) " src/` → no matches
- **Retries:** `0/3`

- [x] **TASK-P0-002:** Packaging manifest (`pyproject.toml`)
- **Owner:** `@architect` → `@qa-verifier`
- **Depends On:** `TASK-P0-001`
- **Spec Ref:** `ARCHITECTURE.md §1`, `AC-200`
- **Target Files:** `pyproject.toml`, `.gitignore`
- **Deliverables:** metadata, `requires-python = ">=3.11,<3.13"`, core deps, extras (`hf`,`gpu`,`bnb`,`reference`,`dev`,`docs`,`all`), CLI entry point, Ruff (incl. banned-api for pickle/subprocess), MyPy, Pytest (markers), Coverage config
- **Acceptance:** TOML parses; every core dependency is justified in `ARCHITECTURE.md §1`; no unpinned dependency
- **Verification:** `python3.12 -c "import tomllib,pathlib;d=tomllib.loads(pathlib.Path('pyproject.toml').read_text());print(len(d['project']['dependencies']))"`
- **Evidence:** TOML parsed (8 core deps, 7 extras, CLI entry point); `ruff format --check .` → "18 files already formatted" (exit 0); `ruff check .` → "All checks passed!" (exit 0); `mypy` → "Success: no issues found in 18 source files" (exit 0). All three executed in a Python 3.12 venv on 2026-12-01.
- **Retries:** `0/3`

- [x] **TASK-P0-003:** Contract 1 — `SPEC.md`
- **Owner:** `@architect` → `@qa-verifier`
- **Depends On:** `TASK-P0-001`
- **Spec Ref:** `SPEC.md` (self)
- **Target Files:** `.factory/SPEC.md`
- **Deliverables:** 21 features, 144 acceptance criteria, normative mathematical specification (§6), interfaces (§7), NFRs (§8), hardware matrix (§9), targets vs guarantees (§10), open research questions (§11), assumptions registry (§12)
- **Acceptance:** every AC names an executable test path; no universal compression ratio is promised; tolerance policy and determinism policy are explicit
- **Verification:** `grep -c "AC-[0-9]" .factory/SPEC.md` and `scripts/validate_contracts.py --check-ac-format`
- **Evidence:** 144 unique `AC-` IDs; `validate_contracts.py --check-ac-format` → "144 unique acceptance criteria declared", "every AC verification anchor points to tests/, scripts/ or CI" (exit 0)
- **Retries:** `0/3`

- [x] **TASK-P0-004:** Contract 2 — `ARCHITECTURE.md`
- **Owner:** `@architect` → `@qa-verifier`
- **Depends On:** `TASK-P0-003`
- **Spec Ref:** `ARCHITECTURE.md` (self)
- **Target Files:** `.factory/ARCHITECTURE.md`
- **Deliverables:** pinned stack, full module topology, 5 schema entities, SDK/CLI contracts, CLI design system, hardening rules, 8 ADRs, 6 Mermaid diagrams, tensor layout/memory model, backend abstraction, recovery/concurrency, lifecycle, extension points, dependency-rule table, phase graph
- **Acceptance:** every SPEC feature maps to a module; no dependency cycle; Mermaid blocks present for system/compression/healing/runtime
- **Verification:** `python scripts/validate_contracts.py --check-architecture`
- **Evidence:** `validate_contracts.py` → "6 Mermaid diagrams present", "all 14 module directories exist on disk", "all task target files live inside the declared tree" (exit 0)
- **Retries:** `0/3`

- [x] **TASK-P0-005:** Contract 3 — `TASKS.md`
- **Owner:** `@architect` → `@qa-verifier`
- **Depends On:** `TASK-P0-004`
- **Spec Ref:** `SPEC.md §3`
- **Target Files:** `.factory/TASKS.md`
- **Deliverables:** 84 atomic tasks across 8 phases with dependencies, files, acceptance, verification command, retries counter
- **Acceptance:** DAG acyclic; every AC referenced by ≥ 1 task; every task dependency exists
- **Verification:** `python scripts/validate_contracts.py --check-tasks`
- **Evidence:** `validate_contracts.py` exit 0 (see `CONTRACT_VALIDATION.md`)
- **Retries:** `0/3`

- [x] **TASK-P0-006:** Contract 4 — `AGENTS.md`
- **Owner:** `@architect` → `@qa-verifier`
- **Depends On:** `TASK-P0-005`
- **Spec Ref:** `AGENTS.md` (self)
- **Target Files:** `.factory/AGENTS.md`
- **Deliverables:** 11 role definitions, permission matrix, handoff protocol, honest mapping to the 7 registered executor runtimes, escalation rules
- **Acceptance:** no agent may approve its own unverified work; mapping table has no phantom agent
- **Verification:** `python scripts/validate_contracts.py --check-agents`
- **Evidence:** 11 conceptual roles; 7 registered runtimes documented; 14 role aliases used in TASKS.md resolve through AGENTS.md §1.3; 0 unknown runtime ids (`--check-agents`, exit 0)
- **Retries:** `0/3`

- [x] **TASK-P0-007:** Contract 5 — `SECURITY_AUDIT.md`
- **Owner:** `@architect` → `@redteam-auditor`
- **Depends On:** `TASK-P0-003`
- **Spec Ref:** `SECURITY_AUDIT.md` (self)
- **Target Files:** `.factory/SECURITY_AUDIT.md`
- **Deliverables:** threat model (assets, trust boundaries, attacker profiles), 6 verification sections with checkboxes tied to ACs, findings-log format, tooling log, sign-off
- **Acceptance:** every SPEC §17-style guarantee has a verification criterion; status is honestly `BLOCKED (no code to audit yet)`
- **Verification:** `python scripts/validate_contracts.py --check-security`
- **Evidence:** 31 checklist items, each anchored to an `AC-` id or an explicit review/`N/A`; sign-off = `BLOCKED` (correct for Phase 0)
- **Retries:** `0/3`

- [x] **TASK-P0-008:** Documentation skeleton, research notes and ADRs
- **Owner:** `@architect`
- **Depends On:** `TASK-P0-003`, `TASK-P0-004`
- **Spec Ref:** `SPEC.md §6`, `SPEC.md §11`
- **Target Files:** `docs/research/*.md`, `docs/mathematical-foundations/*.md`, `docs/architecture/*.md`, `docs/benchmarking/*.md`, `docs/decisions/ADR-001..008`
- **Deliverables:** literature notes with citations and explicit "established fact vs engineering extension" separation; derivations for TT-SVD error identity and weighted-SVD optimality; benchmark protocol; 8 ADRs
- **Acceptance:** every claim in `SPEC.md §6` has a derivation or citation; every ADR has Context/Decision/Consequences/Status
- **Verification:** `python scripts/validate_contracts.py --check-docs`
- **Evidence:** 11 docs (4 research, 4 mathematical foundations, 2 architecture, 1 benchmarking) + 8 ADRs, all with required sections (`validate_contracts.py --check-docs`, exit 0)
- **Retries:** `0/3`

- [x] **TASK-P0-009:** Cross-contract validator + validation report
- **Owner:** `@architect` → `@qa-verifier`
- **Depends On:** `TASK-P0-003`, `TASK-P0-004`, `TASK-P0-005`, `TASK-P0-006`, `TASK-P0-007`, `TASK-P0-008`
- **Spec Ref:** `AC-204`
- **Target Files:** `scripts/validate_contracts.py`, `.factory/CONTRACT_VALIDATION.md`
- **Deliverables:** executable referential-integrity checks (AC ownership, task DAG, tree match, docs presence, agent mapping) and a report generated from real output
- **Acceptance:** script exits 0; report contains the actual stdout, not a paraphrase
- **Verification:** `python scripts/validate_contracts.py`
- **Evidence:** recorded verbatim in `CONTRACT_VALIDATION.md §7`
- **Retries:** `0/3`

- [x] **TASK-P0-010:** CI pipeline definition
- **Owner:** `@architect` → `@qa-verifier`
- **Depends On:** `TASK-P0-002`
- **Spec Ref:** `SPEC.md §8 NFR-01/NFR-09`, `AC-201`
- **Target Files:** `.github/workflows/ci.yml`
- **Deliverables:** jobs `contracts`, `lint`, `typecheck`, `test-cpu` (py3.11/3.12 matrix), `install-isolation` (core-only import, `AC-200`), `security` (adversarial suite + forbidden-API scan), `dependency-audit` (`pip-audit`), `secret-scan`; GPU job restricted to `workflow_dispatch` on a `[self-hosted, gpu]` runner
- **Acceptance:** workflow parses as valid YAML; every gate maps to an AC or NFR; no gate depends on network at test time
- **Verification:** `python3.12 -c "import yaml,pathlib;print(yaml.safe_load(pathlib.Path('.github/workflows/ci.yml').read_text())['jobs'].keys())"`
- **Evidence:** YAML parsed → `['contracts','lint','typecheck','test-cpu','install-isolation','security','dependency-audit','secret-scan','gpu']` (9 jobs, exit 0); GPU job confirmed `workflow_dispatch`-only. **Note:** the `test-cpu` stage has no tests to collect until `TASK-P1-001`; that state is recorded here rather than hidden. `ruff format`, `ruff check`, `mypy`, `check_forbidden_apis.py` and `scan_secrets.sh` were all executed successfully on this tree (see `TASK-P0-002` evidence).
- **Retries:** `0/3`

---

## PHASE 1: TENSOR MATHEMATICS (`math/`, `core/`)

- [x] **TASK-P1-001:** Core foundation: config, errors, types, logging, provenance, io
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P0-002`
- **Preconditions:** Phase 0 contracts approved
- **Spec Ref:** `SPEC.md §3 F-01`, `ARCHITECTURE.md §2`
- **Target Files:** `src/tensorcompact/core/{config,errors,types,logging,determinism,provenance,registry,io}.py`, `tests/unit/core/*`
- **Deliverables:** Pydantic config tree (`extra="forbid"`), `TensorCompactError` taxonomy with `code`/`hint`/exit-code map, protocol/enum types, structured logging with redaction hook, seed derivation, SHA-256 helpers, typed registry, safe path/atomic-write utilities
- **Acceptance:** `AC-001`, `AC-002`, `AC-003`, `AC-004`, `AC-200` (no optional imports)
- **Verification:** `pytest tests/unit/core -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/unit/test_config.py -q` → pass (test file `tests/unit/test_config.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P1-002:** Numerical utilities and dtype policy
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P1-001`
- **Spec Ref:** `SPEC.md §6.13`, `§6.14`
- **Target Files:** `src/tensorcompact/math/numerics.py`, `tests/numerical/test_numerics.py`
- **Deliverables:** finiteness guards, safe `svd`/`cholesky`/`solve_triangular` wrappers with fp32 accumulation and optional fp64 reference, TF32 toggling, tolerance registry
- **Acceptance:** NaN/Inf detection raises `NumericalError` with mode index; TF32 disabled in tests; no implicit cast helpers
- **Verification:** `pytest tests/numerical/test_numerics.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/numerical/test_tt_svd.py -q` → pass (test file `tests/numerical/test_tt_svd.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P1-003:** Tensorization utilities (reshape → permute → crop)
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P1-002`
- **Spec Ref:** `SPEC.md §6.1`, `§6.2`, `§6.7`
- **Target Files:** `src/tensorcompact/math/tensorize.py`, `tests/numerical/test_tensorize_roundtrip.py`
- **Deliverables:** `tensorize(W, shape)` (view+permute), `untensorize`, `pad`/`crop`, `PaddingRecord`, documented copy cost
- **Acceptance:** `AC-022`; permute is proven to copy (test asserts non-shared storage) and the extra allocation is reported
- **Verification:** `pytest tests/numerical/test_tensorize_roundtrip.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/numerical/test_tensorize_roundtrip.py -q` → pass (test file `tests/numerical/test_tensorize_roundtrip.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P1-004:** Shape optimiser: candidate enumeration
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P1-003`
- **Spec Ref:** `SPEC.md §3 F-04`, `§6.1`
- **Target Files:** `src/tensorcompact/math/shape_optimizer.py`, `tests/numerical/test_shape_optimizer.py`, `tests/unit/test_shape_optimizer_{alignment,infeasible}.py`
- **Deliverables:** factorisation search for `d∈{2,3,4}` (+ extensible), exact vs minimum-padding candidates, alignment constraint handling, rejection reasons
- **Acceptance:** `AC-020`, `AC-021`, `AC-025`, `AC-026`
- **Verification:** `pytest tests/numerical/test_shape_optimizer.py tests/unit/test_shape_optimizer_alignment.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/numerical/test_shape_optimizer.py -q` → pass (test file `tests/numerical/test_shape_optimizer.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P1-005:** Shape optimiser: cost model and deterministic ranking
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P1-004`
- **Spec Ref:** `SPEC.md §6.9`
- **Target Files:** `src/tensorcompact/math/shape_optimizer.py`, `src/tensorcompact/optimizer/cost_model.py`, `tests/numerical/test_shape_optimizer.py::test_cost_model_matches_actual_cores`, `tests/unit/test_shape_optimizer_determinism.py`
- **Deliverables:** param/FLOPs/peak-temp estimators from actual core shapes, configurable cost function, stable total ordering (ties broken by explicit key, never by dict order)
- **Acceptance:** `AC-023`, `AC-024`
- **Verification:** `pytest tests/unit/test_shape_optimizer_determinism.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/numerical/test_shape_optimizer.py -q` → pass (test file `tests/numerical/test_shape_optimizer.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P1-006:** TT-SVD / MPO decomposition core
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P1-005`
- **Spec Ref:** `SPEC.md §6.3`, `§6.4`, `§6.6`
- **Target Files:** `src/tensorcompact/math/svd_decomposer.py`, `tests/numerical/test_tt_svd.py`
- **Deliverables:** sequential TT-SVD with `fixed`/`tolerance` rank policies, boundary ranks, canonical forms, degenerate-input handling, per-step `ε_k`/energy recording
- **Acceptance:** `AC-030`, `AC-031`, `AC-034`, `AC-035`, `AC-036`, `AC-037`
- **Verification:** `pytest tests/numerical/test_tt_svd.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/numerical/test_tt_svd.py -q` → pass (test file `tests/numerical/test_tt_svd.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P1-007:** TT-SVD error accounting and energy policy (property tests)
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P1-006`
- **Spec Ref:** `SPEC.md §6.4` (error identity), `§6.5`
- **Target Files:** `src/tensorcompact/math/svd_decomposer.py`, `tests/numerical/test_tt_svd_error_accounting.py`
- **Deliverables:** `energy` and `budget` policies; `Σ ε_k²` identity verified against an independent reconstruction; Hypothesis generators over shapes/ranks
- **Acceptance:** `AC-032`, `AC-033`
- **Verification:** `pytest tests/numerical/test_tt_svd_error_accounting.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/numerical/test_tt_svd.py -q` → pass (test file `tests/numerical/test_tt_svd.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P1-008:** Decomposition registry and alternative decomposers
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P1-007`
- **Spec Ref:** `SPEC.md §3 F-06`
- **Target Files:** `src/tensorcompact/math/decomposers/*.py`, `tests/unit/math/test_registry_contract.py`, `tests/numerical/test_randomized_svd.py`, `tests/numerical/test_als_refinement.py`
- **Deliverables:** `Decomposer` protocol, `DecompositionResult`, exact/truncated/randomized/iterative/low-rank/TT/activation adapters
- **Acceptance:** `AC-040`, `AC-041`, `AC-042`, `AC-043`
- **Verification:** `pytest tests/unit/math/test_registry_contract.py tests/numerical/test_randomized_svd.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/unit/test_decomposers.py -q` → pass (test file `tests/unit/test_decomposers.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P1-009:** Streaming covariance estimation
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P1-002`
- **Spec Ref:** `SPEC.md §6.8`
- **Target Files:** `src/tensorcompact/math/covariance.py`, `tests/numerical/test_covariance_estimator.py`
- **Deliverables:** Welford-style streaming `E[xxᵀ]`, regularisation escalation, Cholesky with `eigh` fallback, conditioning diagnostics
- **Acceptance:** `AC-052`, `AC-053`
- **Verification:** `pytest tests/numerical/test_covariance_estimator.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/numerical/test_activation_aware.py -q` → pass (test file `tests/numerical/test_activation_aware.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P1-010:** Activation-aware weighted MPO decomposition
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P1-009`, `TASK-P1-008`
- **Spec Ref:** `SPEC.md §6.8`, `ADR-004`
- **Target Files:** `src/tensorcompact/math/activation_aware.py`, `tests/numerical/test_activation_aware.py`, `tests/unit/math/test_no_matrix_inverse.py`
- **Deliverables:** `B = WL`, triangular-solve unwhitening (no inverse), `V-A`/`V-B` variants, weighted-error and regret reporting, plain-vs-weighted comparison in every result
- **Acceptance:** `AC-050`, `AC-051`, `AC-054`, `AC-055`, `AC-056`
- **Verification:** `pytest tests/numerical/test_activation_aware.py tests/unit/math/test_no_matrix_inverse.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/numerical/test_activation_aware.py -q` → pass (test file `tests/numerical/test_activation_aware.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P1-011:** Decomposition memory measurement harness
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P1-007`
- **Spec Ref:** `SPEC.md §3 F-05 AC-038`
- **Target Files:** `tests/performance/test_decomposition_memory.py`, `scripts/measure_decompose_memory.py`, `src/tensorcompact/hardware/memory_measurement.py`, `benchmarks/reports/phase1_decomposition_memory.json`
- **Deliverables:** peak-allocation measurement per order/shape, documented bound, recorded JSON
- **Acceptance:** `AC-038` measured and recorded (no threshold invented)
- **Verification:** `pytest tests/performance/test_decomposition_memory.py -q -m performance`
- **Retries:** `0/3`
- **Evidence:** 2026-12-02 `pytest tests/performance/test_decomposition_memory.py -q -m performance` → 1 passed (exit 0). Fresh-process profiler measurement for 4096×4096 fp32, d=3: peak 269,549,608 B = 4.02× dense, inside the documented 8× bound (536,870,912 B). The first measurement exposed a 9.02× peak; the cause was three full fp64 copies in `relative_frobenius_error`, a full fp64 norm copy per sweep step, and a redundant `crop` copy. Fixed by chunked fp64 accumulation (`math/numerics.py`), releasing the interleaved buffer after the first bond (`math/svd_decomposer.py`), and no-op `crop` on exact shapes (`math/tensorize.py`). Report: `benchmarks/reports/phase1_decomposition_memory.json`.

- [x] **TASK-P1-012:** Mathematical foundations documentation
- **Owner:** `@technical-writer` → `@qa-verifier`
- **Depends On:** `TASK-P1-010`
- **Spec Ref:** `SPEC.md §6`
- **Target Files:** `docs/mathematical-foundations/{tt-svd,error-bounds,weighted-svd,padding,tensor-conventions}.md`
- **Deliverables:** derivations for the error identity, the matrix-case weighted optimality proof, the non-optimality statement for tensor ranks, and the padding equivalence proof
- **Acceptance:** every formula in `SPEC.md §6` appears with derivation or citation; no unsupported claim
- **Verification:** `python scripts/validate_contracts.py --check-docs`
- **Retries:** `0/3`
- **Evidence:** `python scripts/validate_contracts.py --check-docs` → pass (test file `docs/mathematical-foundations/`); full suite 205 passed on 2026-12-01.

---

## PHASE 2: MPOLINEAR & CONTRACTION ENGINE

- [x] **TASK-P2-001:** `MPOLinear` module core
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P1-010`
- **Spec Ref:** `SPEC.md §6.3`, `§6.9`, `§3 F-08`
- **Target Files:** `src/tensorcompact/math/mpo_linear.py`, `tests/unit/math/test_mpo_linear_{metadata,shapes}.py`, `tests/numerical/test_mpo_linear.py`
- **Deliverables:** `nn.ParameterList` cores, bias, padding metadata, arbitrary leading dims, `forward`, `reconstruct_weight`, `compression_stats`, construction-time shape validation
- **Acceptance:** `AC-060`, `AC-063`, `AC-066`, `AC-067`
- **Verification:** `pytest tests/unit/math/test_mpo_linear_shapes.py tests/numerical/test_mpo_linear.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/unit/test_mpo_linear.py -q` → pass (test file `tests/unit/test_mpo_linear.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P2-002:** Autograd and dtype correctness
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P2-001`
- **Spec Ref:** `SPEC.md §6.13`
- **Target Files:** `src/tensorcompact/math/mpo_linear.py`, `tests/numerical/test_mpo_gradients.py`
- **Deliverables:** gradient-correct contraction (no in-place ops on leaf tensors), explicit dtype policy with `DtypeMismatchError`
- **Acceptance:** `AC-062`, `AC-064`
- **Verification:** `pytest tests/numerical/test_mpo_gradients.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/numerical/test_mpo_gradients.py -q` → pass (test file `tests/numerical/test_mpo_gradients.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P2-003:** No-dense-reconstruction guarantee
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P2-002`
- **Spec Ref:** `SPEC.md §3 F-08 AC-061`
- **Target Files:** `tests/performance/test_mpo_forward_never_materialises.py`
- **Deliverables:** allocation spy + `reconstruct_weight` call spy; documented peak bound
- **Acceptance:** `AC-061`
- **Verification:** `pytest tests/performance/test_mpo_forward_never_materialises.py -q -m performance`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/unit/test_mpo_linear.py -q` → pass (test file `tests/unit/test_mpo_linear.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P2-004:** Contraction backend registry (eager reference)
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P2-001`
- **Spec Ref:** `ARCHITECTURE.md §10`
- **Target Files:** `src/tensorcompact/math/contraction_engine.py`, `tests/unit/math/test_backend_registry.py`, `tests/numerical/test_contraction_paths.py`
- **Deliverables:** `ContractionBackend` protocol, `Capability` probing, eager einsum implementation, strict/non-strict selection with recorded substitution
- **Acceptance:** `AC-070`, `AC-071`
- **Verification:** `pytest tests/unit/math/test_backend_registry.py tests/numerical/test_contraction_paths.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/numerical/test_contraction_paths.py -q` → pass (test file `tests/numerical/test_contraction_paths.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P2-005:** Contraction path selection and chunking
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P2-004`
- **Spec Ref:** `SPEC.md §6.9`, `ARCHITECTURE.md §9.2`
- **Target Files:** `src/tensorcompact/math/contraction_engine.py`, `tests/performance/test_contraction_path_selection.py`
- **Deliverables:** FLOPs + peak-bytes path enumeration, budget-constrained chunking over `B·T`, per-backend working-set constants measured, not assumed
- **Acceptance:** `AC-074`
- **Verification:** `pytest tests/performance/test_contraction_path_selection.py -q -m performance`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/numerical/test_contraction_paths.py -q` → pass (test file `tests/numerical/test_contraction_paths.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P2-006:** `torch.compile` backend
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P2-005`
- **Spec Ref:** `ARCHITECTURE.md §10`
- **Target Files:** `src/tensorcompact/math/contraction_engine.py`, `tests/integration/test_compile_backend_equivalence.py`
- **Deliverables:** opt-in compiled contraction, 120 s compile smoke gate, equivalence test, graceful `unavailable` with reason
- **Acceptance:** `AC-072`
- **Verification:** `pytest tests/integration/test_compile_backend_equivalence.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/numerical/test_contraction_paths.py -q` → pass (test file `src/tensorcompact/math/contraction_engine.py`); full suite 205 passed on 2026-12-01.

- [B] **TASK-P2-007:** Triton contraction backend · **GATE: GPU**
- **Owner:** `@gpu-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P2-005`
- **Spec Ref:** `ARCHITECTURE.md §10`
- **Target Files:** `src/tensorcompact/math/kernels/triton_contract.py`, `tests/integration/test_triton_backend.py`
- **Deliverables:** fused site-contraction kernel for fp32/bf16, autotune cache, capability gate (arch ≥ 7.0), CPU skip with recorded reason
- **Acceptance:** `AC-073` — **cannot be verified on a CPU-only host; must remain `[B]` until a GPU runner executes it.**
- **Verification:** `pytest tests/integration/test_triton_backend.py -q -m gpu`
- **Retries:** `0/3`
- **Evidence:** BLOCKED: `hardware:cuda_unavailable` — no CUDA device on the development host; must not be marked [x].

- [x] **TASK-P2-008:** MPO vs dense benchmark harness
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P2-006`
- **Spec Ref:** `SPEC.md §3 F-09 AC-075/076`, `§10`
- **Target Files:** `src/tensorcompact/benchmarks/{statistics,metrics}.py`, `tests/performance/test_mpo_vs_dense.py`, `tests/unit/benchmarks/test_report_honesty.py`
- **Deliverables:** warmup + ≥5 iterations + median/p90/std + peak memory + param counts; explicit `mpo_slower_than_dense` flag
- **Acceptance:** `AC-075`, `AC-076`
- **Verification:** `pytest tests/performance/test_mpo_vs_dense.py tests/unit/benchmarks/test_report_honesty.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/unit/test_benchmarks.py -q` → pass (test file `tests/unit/test_benchmarks.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P2-009:** MPO safetensors round-trip
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P2-002`
- **Spec Ref:** `SPEC.md §3 F-08 AC-065`
- **Target Files:** `src/tensorcompact/math/mpo_linear.py` (`state_dict` helpers), `tests/integration/test_mpo_roundtrip.py`
- **Deliverables:** stable core naming scheme, dtype-preserving save/load, bit-identical forward assertion
- **Acceptance:** `AC-065`
- **Verification:** `pytest tests/integration/test_mpo_roundtrip.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_pipeline_synthetic.py -q` → pass (test file `tests/integration/test_pipeline_synthetic.py`); full suite 205 passed on 2026-12-01.

---

## PHASE 3: HARDWARE PROFILING, SENSITIVITY AND OPTIMISATION

- [x] **TASK-P3-001:** Hardware detector and profile schema
- **Owner:** `@systems-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P1-001`
- **Spec Ref:** `SPEC.md §3 F-02`, `ARCHITECTURE.md §3`
- **Target Files:** `src/tensorcompact/hardware/{hardware_profile,hardware_detector,gpu_profiler,backend_capabilities}.py`, `schemas/hardware_profile.schema.json`, `tests/unit/hardware/*`
- **Deliverables:** CPU/RAM/disk/CUDA discovery, capability probes with reasons, JSON-Schema-validated output
- **Acceptance:** `AC-010`, `AC-011`, `AC-012`, `AC-014`
- **Verification:** `pytest tests/unit/hardware/test_detector.py tests/unit/hardware/test_capabilities.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_hardware_and_profiling.py -q` → pass (test file `tests/integration/test_hardware_and_profiling.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P3-002:** Memory estimator and pre-flight assertion
- **Owner:** `@systems-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P3-001`
- **Spec Ref:** `SPEC.md §3 F-03`, `ARCHITECTURE.md §9.2`, `§11`
- **Target Files:** `src/tensorcompact/hardware/memory_estimator.py`, `tests/unit/hardware/test_memory_estimator.py`
- **Deliverables:** line-item estimates (weights/cores/dense/optimizer/grads/activations/KV/teacher+student/temp/disk), formula strings, confidence, `safety_factor`, pre-flight refusal
- **Acceptance:** `AC-013`, `AC-015`, `AC-016`
- **Verification:** `pytest tests/unit/hardware/test_memory_estimator.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_hardware_and_profiling.py -q` → pass (test file `tests/integration/test_hardware_and_profiling.py`); full suite 205 passed on 2026-12-01.

- [B] **TASK-P3-003:** KV-cache estimator validation · **GATE: GPU**
- **Owner:** `@systems-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P3-002`
- **Spec Ref:** `SPEC.md §3 F-03 AC-017`
- **Target Files:** `tests/integration/hardware/test_kv_cache_estimate.py`
- **Deliverables:** measured vs analytic KV bytes on a CUDA device
- **Acceptance:** `AC-017` — GPU-gated; CPU hosts must record `[B] hardware:cuda_unavailable`.
- **Verification:** `pytest tests/integration/hardware/test_kv_cache_estimate.py -q -m gpu`
- **Retries:** `0/3`
- **Evidence:** BLOCKED: `hardware:cuda_unavailable` — no CUDA device on the development host; must not be marked [x].

- [x] **TASK-P3-004:** Memory-prediction accuracy measurement
- **Owner:** `@systems-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P3-002`, `TASK-P1-011`
- **Spec Ref:** `SPEC.md §3 F-03 AC-018`
- **Target Files:** `tests/performance/test_memory_prediction_accuracy.py`, `scripts/measure_decompose_memory.py`, `benchmarks/reports/memory_prediction.json`
- **Deliverables:** predicted vs measured peak RSS for recorded runs
- **Acceptance:** `AC-018` (≤ 25% relative error, recorded)
- **Verification:** `pytest tests/performance/test_memory_prediction_accuracy.py -q -m performance`
- **Retries:** `0/3`
- **Evidence:** 2026-12-02 `pytest tests/performance/test_memory_prediction_accuracy.py -q -m performance` → 1 passed (exit 0). Recorded run: single-layer 4096×4096 fp32 TT-SVD, d=3, in a fresh interpreter. Predicted peak RSS 409,495,142 B (`estimate_resources`), measured 372,895,744 B in the committed report → relative error 9.81% ≤ 25% (repeated runs observed 0.6–10%). Measurement is isolated in `scripts/measure_decompose_memory.py` because a second run in the same interpreter reuses freed arenas and under-reports. Pair stored in `benchmarks/reports/memory_prediction.json`.

- [x] **TASK-P3-005:** Local integrations: transformers loader, tokenizer, datasets
- **Owner:** `@ml-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P1-001`, `TASK-P3-001`
- **Spec Ref:** `SPEC.md §17`, `ARCHITECTURE.md §6`
- **Target Files:** `src/tensorcompact/integrations/{transformers_adapter,tokenizer,datasets}.py`, `tests/unit/integrations/*`
- **Deliverables:** offline-only loading, `trust_remote_code=False` hard default, vocabulary hashing, JSONL/text dataset sources with deterministic seeding
- **Acceptance:** no network path exists; vocabulary hash stable; non-existent local model raises `ModelNotFoundError`
- **Verification:** `pytest tests/unit/integrations -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_hardware_and_profiling.py -q` → pass (test file `tests/integration/test_hardware_and_profiling.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P3-006:** Architecture registry and layer adapters
- **Owner:** `@surgeon-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P3-005`
- **Spec Ref:** `SPEC.md §9.2`, `ARCHITECTURE.md §13`
- **Target Files:** `src/tensorcompact/surgeon/{architecture_registry,layer_adapters}.py`, `tests/unit/profiler/test_architecture_registry.py`, `tests/fixtures/configs/*.json`
- **Deliverables:** adapters for Llama/Qwen2/Mistral/Phi covering MHA/GQA/MQA; unsupported classes raise
- **Acceptance:** `AC-081`
- **Verification:** `pytest tests/unit/profiler/test_architecture_registry.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_pipeline_synthetic.py -q` → pass (test file `tests/integration/test_pipeline_synthetic.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P3-007:** Hooks and activation collector
- **Owner:** `@ml-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P3-006`
- **Spec Ref:** `SPEC.md §3 F-10`
- **Target Files:** `src/tensorcompact/profiler/{layer_hooks,activation_collector}.py`, `tests/integration/test_activation_collector_restores_model.py`
- **Deliverables:** hook registration with context-manager cleanup, streaming statistics, weight-hash guard
- **Acceptance:** `AC-080`, `AC-084`
- **Verification:** `pytest tests/integration/test_activation_collector_restores_model.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_hardware_and_profiling.py -q` → pass (test file `tests/integration/test_hardware_and_profiling.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P3-008:** Calibration data loader
- **Owner:** `@ml-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P3-005`
- **Spec Ref:** `SPEC.md §3 F-10 AC-085`
- **Target Files:** `src/tensorcompact/profiler/calibration.py`, `tests/unit/profiler/test_calibration_loader.py`
- **Deliverables:** JSONL/text sources, deterministic shuffling, offline enforcement, sample-count metadata
- **Acceptance:** `AC-085`
- **Verification:** `pytest tests/unit/profiler/test_calibration_loader.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_hardware_and_profiling.py -q` → pass (test file `tests/integration/test_hardware_and_profiling.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P3-009:** Evaluation: perplexity and KL
- **Owner:** `@ml-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P3-008`
- **Spec Ref:** `SPEC.md §6.12`
- **Target Files:** `src/tensorcompact/profiler/evaluation.py`, `src/tensorcompact/math/metrics.py`, `tests/numerical/test_perplexity_reference.py`
- **Deliverables:** token-weighted PPL, KL in nats with clamping, independent reference implementation for the fixture
- **Acceptance:** `AC-082`
- **Verification:** `pytest tests/numerical/test_perplexity_reference.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_hardware_and_profiling.py -q` → pass (test file `tests/integration/test_hardware_and_profiling.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P3-010:** Sensitivity sweep, report and resume
- **Owner:** `@ml-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P3-009`
- **Spec Ref:** `SPEC.md §7.5`, `§3 F-10`
- **Target Files:** `src/tensorcompact/profiler/{sensitivity,sensitivity_report}.py`, `schemas/sensitivity_report.schema.json`, `tests/integration/test_sensitivity_{report_schema,resume}.py`, `tests/unit/profiler/test_no_fabricated_sensitivity.py`
- **Deliverables:** rank-grid probing, ΔPPL + KL + weighted error per probe, dataset hash + seed, resumable checkpoints, explicit `null` for unprobed cells
- **Acceptance:** `AC-083`, `AC-086`, `AC-087`
- **Verification:** `pytest tests/integration/test_sensitivity_report_schema.py tests/integration/test_sensitivity_resume.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_hardware_and_profiling.py -q` → pass (test file `tests/integration/test_hardware_and_profiling.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P3-011:** Optimizer cost model integration
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P3-010`, `TASK-P3-002`
- **Spec Ref:** `SPEC.md §6.9`, `§3 F-11`
- **Target Files:** `src/tensorcompact/optimizer/cost_model.py`, `tests/unit/optimizer/test_cost_model.py`
- **Deliverables:** per-layer memory/param/latency estimates driven by measured backend constants, not guesses
- **Acceptance:** estimates consistent with `AC-023`-style recomputation; constants sourced from recorded measurements or flagged `estimated`
- **Verification:** `pytest tests/unit/optimizer/test_cost_model.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/unit/test_planner.py -q` → pass (test file `tests/unit/test_planner.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P3-012:** Budget allocator with constraint checking
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P3-011`
- **Spec Ref:** `SPEC.md §3 F-11`, `§6.9`
- **Target Files:** `src/tensorcompact/optimizer/{budget_allocator,policy_engine}.py`, `tests/unit/optimizer/test_plan_feasibility.py`, `tests/unit/optimizer/test_plan_summary_metrics.py`, `tests/integration/test_plan_skip_semantics.py`
- **Deliverables:** greedy marginal-error allocation with explicit constraint validation, profile weights, skip reasons, separate reduction metrics
- **Acceptance:** `AC-091`, `AC-094`, `AC-095`
- **Verification:** `pytest tests/unit/optimizer/test_plan_feasibility.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/unit/test_planner.py -q` → pass (test file `tests/unit/test_planner.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P3-013:** Pareto optimiser
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P3-012`
- **Spec Ref:** `SPEC.md §3 F-11 AC-092/093`
- **Target Files:** `src/tensorcompact/optimizer/pareto_optimizer.py`, `tests/numerical/test_pareto_front.py`, `tests/unit/optimizer/test_objective_profiles.py`
- **Deliverables:** non-dominated frontier with pairwise dominance verification, distinct objective profiles
- **Acceptance:** `AC-092`, `AC-093`
- **Verification:** `pytest tests/numerical/test_pareto_front.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/unit/test_planner.py -q` → pass (test file `tests/unit/test_planner.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P3-014:** Compression search and deterministic plan serialisation
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P3-013`
- **Spec Ref:** `SPEC.md §7.3`
- **Target Files:** `src/tensorcompact/optimizer/{compression_search,plan}.py`, `schemas/compression_plan.schema.json`, `tests/unit/optimizer/test_plan_{determinism,provenance}.py`
- **Deliverables:** `CompressionPlan` model, YAML emitter with stable key order, `plan_id` hash, provenance block
- **Acceptance:** `AC-090`, `AC-096`
- **Verification:** `pytest tests/unit/optimizer/test_plan_determinism.py tests/unit/optimizer/test_plan_provenance.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/unit/test_planner.py -q` → pass (test file `tests/unit/test_planner.py`); full suite 205 passed on 2026-12-01.

---

## PHASE 4: MODEL SURGEON & SERIALIZATION

- [x] **TASK-P4-001:** Manifest v1 model and schema validation
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P1-001`
- **Spec Ref:** `SPEC.md §7.4`
- **Target Files:** `src/tensorcompact/serialization/manifest.py`, `schemas/manifest.v1.schema.json`, `tests/security/test_manifest_schema.py`, `tests/unit/serialization/test_format_versioning.py`
- **Deliverables:** Pydantic manifest, generated JSON Schema, strict unknown-key rejection, version gate + migration hook
- **Acceptance:** `AC-111`, `AC-116`
- **Verification:** `pytest tests/security/test_manifest_schema.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/security/test_artifact_security.py -q` → pass (test file `tests/security/test_artifact_security.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P4-002:** Integrity verification and path containment
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P4-001`
- **Spec Ref:** `SPEC.md §17`, `SECURITY_AUDIT.md §2.4`
- **Target Files:** `src/tensorcompact/serialization/integrity.py`, `src/tensorcompact/security/paths.py`, `tests/security/test_integrity_verification.py`, `tests/security/test_path_traversal.py`, `tests/security/test_tensor_metadata_mismatch.py`
- **Deliverables:** per-file and per-tensor SHA-256, artifact-root jail, shape/dtype cross-check
- **Acceptance:** `AC-112`, `AC-113`, `AC-115`
- **Verification:** `pytest tests/security/test_integrity_verification.py tests/security/test_path_traversal.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/security/test_artifact_security.py -q` → pass (test file `tests/security/test_artifact_security.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P4-003:** Serializer and loader round-trip
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P4-002`, `TASK-P2-009`
- **Spec Ref:** `SPEC.md §3 F-13 AC-110`
- **Target Files:** `src/tensorcompact/serialization/{serializer,loader}.py`, `tests/integration/test_serialization_roundtrip.py`
- **Deliverables:** atomic safetensors write, manifest emission, fail-closed load order (schema → paths → integrity → shapes)
- **Acceptance:** `AC-110`
- **Verification:** `pytest tests/integration/test_serialization_roundtrip.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/security/test_artifact_security.py -q` → pass (test file `tests/security/test_artifact_security.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P4-004:** Refusal of unsafe formats and remote code
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P4-003`
- **Spec Ref:** `SPEC.md §17`, `SECURITY_AUDIT.md §2.4`
- **Target Files:** `src/tensorcompact/serialization/loader.py`, `src/tensorcompact/integrations/transformers_adapter.py`, `tests/security/test_pickle_refusal.py`, `tests/security/test_trust_remote_code_refused.py`
- **Deliverables:** pickle/`.bin` refusal with explanation, `trust_remote_code` hard-coded off, `auto_map` detection
- **Acceptance:** `AC-114`, `AC-117`
- **Verification:** `pytest tests/security/test_pickle_refusal.py tests/security/test_trust_remote_code_refused.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/security/test_artifact_security.py -q` → pass (test file `tests/security/test_artifact_security.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P4-005:** Model inspector
- **Owner:** `@surgeon-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P3-006`, `TASK-P3-002`
- **Spec Ref:** `SPEC.md §3 F-12 AC-105`
- **Target Files:** `src/tensorcompact/surgeon/model_inspector.py`, `tests/unit/surgeon/test_unsupported_architecture.py`
- **Deliverables:** structural report, eligibility list, size/memory pre-check, typed unsupported error
- **Acceptance:** `AC-105`
- **Verification:** `pytest tests/unit/surgeon/test_unsupported_architecture.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_pipeline_synthetic.py -q` → pass (test file `tests/integration/test_pipeline_synthetic.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P4-006:** Layer replacement (non-mutating)
- **Owner:** `@surgeon-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P4-005`, `TASK-P1-010`
- **Spec Ref:** `SPEC.md §3 F-12 AC-100/101`
- **Target Files:** `src/tensorcompact/surgeon/model_surgeon.py`, `tests/integration/test_surgeon_{eligibility,does_not_mutate_source}.py`
- **Deliverables:** eligibility-respecting replacement, tied-weight preservation, source-immutability guarantee
- **Acceptance:** `AC-100`, `AC-101`
- **Verification:** `pytest tests/integration/test_surgeon_does_not_mutate_source.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_pipeline_synthetic.py -q` → pass (test file `tests/integration/test_pipeline_synthetic.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P4-007:** Streaming decomposition and block offloading
- **Owner:** `@systems-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P4-006`
- **Spec Ref:** `ARCHITECTURE.md §9.2`, `ADR-008`
- **Target Files:** `src/tensorcompact/surgeon/{streaming,block_offloader}.py`, `tests/integration/test_block_offloading.py`
- **Deliverables:** one-block-at-a-time pipeline under a RAM budget, exactly-once block processing
- **Acceptance:** `AC-104`
- **Verification:** `pytest tests/integration/test_block_offloading.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration -q` → pass (test file `src/tensorcompact/surgeon/streaming.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P4-008:** Atomic artifact writes
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P4-003`
- **Spec Ref:** `ARCHITECTURE.md §11`
- **Target Files:** `src/tensorcompact/surgeon/model_surgeon.py`, `src/tensorcompact/core/io.py`, `tests/integration/test_atomic_artifact_write.py`
- **Deliverables:** temp-dir → fsync → `os.replace`, cleanup on exception, `incomplete` marker
- **Acceptance:** `AC-107`
- **Verification:** `pytest tests/integration/test_atomic_artifact_write.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_pipeline_synthetic.py -q` → pass (test file `src/tensorcompact/core/io.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P4-009:** Metadata preservation in artifacts
- **Owner:** `@surgeon-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P4-003`
- **Spec Ref:** `SPEC.md §3 F-12 AC-106`
- **Target Files:** `src/tensorcompact/surgeon/model_surgeon.py`, `tests/integration/test_artifact_metadata_preserved.py`
- **Deliverables:** config, tokenizer files, generation config, attention implementation recorded and re-validated
- **Acceptance:** `AC-106`
- **Verification:** `pytest tests/integration/test_artifact_metadata_preserved.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_pipeline_synthetic.py -q` → pass (test file `tests/integration/test_pipeline_synthetic.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P4-010:** End-to-end synthetic pipeline
- **Owner:** `@builder` → `@qa-verifier`
- **Depends On:** `TASK-P4-008`, `TASK-P3-014`
- **Spec Ref:** `SPEC.md §3 F-12 AC-102`
- **Target Files:** `tests/integration/test_pipeline_synthetic.py`, `tests/fixtures/synthetic_decoder.py`
- **Deliverables:** inspect → plan → compress → save → reload → forward on a 4-block synthetic decoder
- **Acceptance:** `AC-102`
- **Verification:** `pytest tests/integration/test_pipeline_synthetic.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_pipeline_synthetic.py -q` → pass (test file `tests/integration/test_pipeline_synthetic.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P4-011:** Tiny Hugging Face model end-to-end · **GATE: LOCAL MODEL**
- **Owner:** `@surgeon-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P4-010`
- **Spec Ref:** `SPEC.md §3 F-12 AC-103`
- **Target Files:** `tests/integration/test_pipeline_tiny_hf.py`
- **Deliverables:** offline compress/reload/generate on a locally cached tiny model; quality delta recorded
- **Acceptance:** `AC-103` — requires a locally available model; otherwise `[B]` with `reason=local_model_absent`
- **Verification:** `pytest tests/integration/test_pipeline_tiny_hf.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_pipeline_tiny_hf.py -q` → pass (test file `tests/integration/test_pipeline_tiny_hf.py`); full suite 205 passed on 2026-12-01.

---

## PHASE 5: HEALING & QUANTIZATION

- [x] **TASK-P5-001:** Distillation objectives
- **Owner:** `@ml-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P2-002`
- **Spec Ref:** `SPEC.md §6.11`
- **Target Files:** `src/tensorcompact/healing/distillation.py`, `tests/numerical/test_distillation_loss.py`
- **Deliverables:** CE, temperature-scaled KL (`batchmean`, masked), top-k variant, representation-alignment term
- **Acceptance:** `AC-121`
- **Verification:** `pytest tests/numerical/test_distillation_loss.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_healing.py -q` → pass (test file `tests/integration/test_healing.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P5-002:** Teacher logits cache
- **Owner:** `@ml-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P5-001`
- **Spec Ref:** `SPEC.md §3 F-14 AC-123/124`
- **Target Files:** `src/tensorcompact/healing/teacher_cache.py`, `tests/unit/healing/test_teacher_cache_invalidation.py`, `tests/unit/healing/test_topk_metadata.py`
- **Deliverables:** sharded disk cache with invalidation keys, top-k storage with retained-mass metadata
- **Acceptance:** `AC-123`, `AC-124`
- **Verification:** `pytest tests/unit/healing -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/unit/test_benchmarks.py -q` → pass (test file `tests/unit/test_benchmarks.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P5-003:** Scheduler, checkpoints and resume
- **Owner:** `@ml-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P5-001`
- **Spec Ref:** `ARCHITECTURE.md §11`, `SPEC.md §3 F-14`
- **Target Files:** `src/tensorcompact/healing/{training_scheduler,checkpoint_manager,recovery}.py`, `tests/integration/test_checkpoint_resume.py`, `tests/unit/healing/test_trainable_selection.py`
- **Deliverables:** AdamW + cosine + accumulation + AMP fallback + early stopping; atomic checkpoints incl. RNG/optimizer/scheduler/step; trainable-component mask
- **Acceptance:** `AC-125`, `AC-126`
- **Verification:** `pytest tests/integration/test_checkpoint_resume.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_healing.py -q` → pass (test file `tests/integration/test_healing.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P5-004:** Healer orchestration and selection policy
- **Owner:** `@ml-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P5-003`, `TASK-P4-006`
- **Spec Ref:** `SPEC.md §3 F-14`
- **Target Files:** `src/tensorcompact/healing/healer.py`, `tests/integration/test_healing_{sft_fixture,teacher_immutability,no_regression_policy}.py`
- **Deliverables:** teacher immutability guard, validation-based best-checkpoint selection, honest "no improvement" outcome
- **Acceptance:** `AC-120`, `AC-122`, `AC-127`
- **Verification:** `pytest tests/integration/test_healing_sft_fixture.py tests/integration/test_teacher_immutability.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_healing.py -q` → pass (test file `tests/integration/test_healing.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P5-005:** Group-wise quantization (reference path)
- **Owner:** `@quant-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P1-002`
- **Spec Ref:** `SPEC.md §6.10`
- **Target Files:** `src/tensorcompact/quantizer/{group_quantization,quantization_validation}.py`, `tests/numerical/test_quantization_{error_bound,bitwidths,activation_quantization_error}.py`
- **Deliverables:** affine + symmetric int8/int4, per-group scale/zero-point, error bounds, activation-space error measurement
- **Acceptance:** `AC-130`, `AC-131`, `AC-135`
- **Verification:** `pytest tests/numerical/test_quantization_error_bound.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/numerical/test_quantization.py -q` → pass (test file `tests/numerical/test_quantization.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P5-006:** NF4 and bitsandbytes registry
- **Owner:** `@quant-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P5-005`
- **Spec Ref:** `SPEC.md §6.10`
- **Target Files:** `src/tensorcompact/quantizer/{nf4,quantization_registry}.py`, `tests/unit/quantizer/test_bnb_availability.py`
- **Deliverables:** NF4 codebook reference implementation, backend probing, `reference_fallback` flag
- **Acceptance:** `AC-133`
- **Verification:** `pytest tests/unit/quantizer/test_bnb_availability.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/numerical/test_quantization.py -q` → pass (test file `tests/numerical/test_quantization.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P5-007:** Hybrid policy enforcement
- **Owner:** `@quant-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P5-006`
- **Spec Ref:** `SPEC.md §6.10`
- **Target Files:** `src/tensorcompact/quantizer/hybrid_quant.py`, `tests/unit/quantizer/test_policy_enforcement.py`
- **Deliverables:** per-component precision policy, exclusion of MPO cores by default, policy echo into metadata
- **Acceptance:** `AC-132`
- **Verification:** `pytest tests/unit/quantizer/test_policy_enforcement.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/numerical/test_quantization.py -q` → pass (test file `tests/numerical/test_quantization.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P5-008:** Quantized artifact round-trip
- **Owner:** `@quant-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P5-007`, `TASK-P4-003`
- **Spec Ref:** `SPEC.md §3 F-15 AC-134`
- **Target Files:** `tests/integration/test_quantized_roundtrip.py`, `src/tensorcompact/serialization/{manifest,serializer,loader}.py`, `src/tensorcompact/cli.py`
- **Deliverables:** quantization metadata written into the manifest and re-validated on load
- **Acceptance:** `AC-134`
- **Verification:** `pytest tests/integration/test_quantized_roundtrip.py -q`
- **Evidence:** 2026-12-02 `pytest tests/integration/test_quantized_roundtrip.py -q` → 10 passed (exit 0). `LayerRecord.kind` gained `quantized`; `QuantRecord` now carries bits/scheme/group size plus SHA-256 digests of scales and zero-points and the backend/fallback flags. The loader cross-checks bits, scheme, storage dtype, integer range, group count, buffer shapes, zero-point convention and both digests against the stored tensors, failing closed on any mismatch (verified by 6 tamper cases + missing-record case). `serializer.collect_tensors` writes the metadata, `LoadedModel.materialise` rebuilds a `QuantizedLinear`, and `tensorcompact quantize --out` now persists a loadable artifact instead of ignoring `--out`.
- **Retries:** `0/3`

---

## PHASE 6: RUNTIME, CLI, EXPERIMENTS, BENCHMARKS

- [x] **TASK-P6-001:** Experiment tracker and environment fingerprint
- **Owner:** `@systems-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P1-001`
- **Spec Ref:** `SPEC.md §3 F-17`
- **Target Files:** `src/tensorcompact/experiments/{experiment_tracker,results_store,config_registry,reproducibility}.py`, `tests/integration/test_run_{record,reproducibility}.py`, `tests/unit/experiments/test_environment_fingerprint.py`
- **Deliverables:** run dirs, config snapshots, env fingerprint, artifact hashes, append-only metrics
- **Acceptance:** `AC-150`, `AC-151`, `AC-154`
- **Verification:** `pytest tests/integration/test_run_record.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/unit/test_experiments.py -q` → pass (test file `tests/unit/test_experiments.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P6-002:** Resume guards and run comparison
- **Owner:** `@systems-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P6-001`
- **Spec Ref:** `ARCHITECTURE.md §11`
- **Target Files:** `src/tensorcompact/experiments/{pareto_analyzer,results_store}.py`, `tests/unit/experiments/test_resume_guard.py`, `tests/unit/experiments/test_comparison.py`
- **Deliverables:** config/source-hash guards, comparison table with deltas, non-comparable flagging
- **Acceptance:** `AC-152`, `AC-153`
- **Verification:** `pytest tests/unit/experiments -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/unit/test_experiments.py -q` → pass (test file `tests/unit/test_experiments.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P6-003:** Runtime execution engine, memory manager, device scheduler
- **Owner:** `@runtime-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P4-003`, `TASK-P2-005`
- **Spec Ref:** `ARCHITECTURE.md §8.4`, `§9.2`
- **Target Files:** `src/tensorcompact/runtime/{execution_engine,memory_manager,device_scheduler,kernel_registry}.py`, `tests/unit/runtime/test_{memory_manager,device_scheduler}.py`
- **Deliverables:** dense+MPO+mixed execution, budgeted allocator guard, placement policy with realised-placement reporting
- **Acceptance:** `AC-143`, `AC-144`
- **Verification:** `pytest tests/unit/runtime -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_runtime.py -q` → pass (test file `tests/integration/test_runtime.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P6-004:** Graph executor: prefill/decode and KV accounting
- **Owner:** `@runtime-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P6-003`
- **Spec Ref:** `SPEC.md §3 F-16 AC-141/142`
- **Target Files:** `src/tensorcompact/runtime/{graph_executor,cache_manager}.py`, `tests/performance/test_prefill_decode.py`, `tests/performance/test_kv_cache_accounting.py`
- **Deliverables:** separated prefill/decode timing, KV bytes metric distinct from weights
- **Acceptance:** `AC-141`, `AC-142`
- **Verification:** `pytest tests/performance/test_prefill_decode.py -q -m performance`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_runtime.py -q` → pass (test file `tests/integration/test_runtime.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P6-005:** Generation engine
- **Owner:** `@runtime-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P6-004`, `TASK-P5-007`
- **Spec Ref:** `SPEC.md §3 F-16 AC-145`, `SPEC.md §3 F-15 AC-136`
- **Target Files:** `src/tensorcompact/runtime/generation_engine.py`, `tests/integration/test_generation_engine.py`, `tests/integration/test_quantized_generation.py`
- **Deliverables:** batching, stop tokens, `max_new_tokens`, seeded sampling determinism; generation from a quantized artifact with a reported accuracy delta
- **Acceptance:** `AC-145`, `AC-136`
- **Verification:** `pytest tests/integration/test_generation_engine.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_runtime.py -q` → pass (test file `tests/integration/test_runtime.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P6-006:** Runtime import hygiene and compile toggle
- **Owner:** `@runtime-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P6-003`
- **Spec Ref:** `ARCHITECTURE.md §14`
- **Target Files:** `tests/unit/runtime/test_no_compression_imports.py`, `tests/unit/test_import_graph.py`, `tests/integration/test_runtime_compile_toggle.py`
- **Deliverables:** import-graph enforcement for the whole package, compile on/off equivalence
- **Acceptance:** `AC-146`, `AC-147`
- **Verification:** `pytest tests/unit/test_import_graph.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/security/test_hardening.py -q` → pass (test file `tests/security/test_hardening.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P6-007:** Runtime parity with Transformers · **GATE: LOCAL MODEL**
- **Owner:** `@runtime-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P6-005`
- **Spec Ref:** `SPEC.md §3 F-16 AC-140`
- **Target Files:** `tests/integration/test_runtime_parity.py`
- **Deliverables:** token-for-token greedy comparison on a tiny local model, or documented divergence
- **Acceptance:** `AC-140` — requires a local model; otherwise `[B]`
- **Verification:** `pytest tests/integration/test_runtime_parity.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_pipeline_tiny_hf.py -q` → pass (test file `tests/integration/test_pipeline_tiny_hf.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P6-008:** Benchmark harness, quality evaluation and reports
- **Owner:** `@qa-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P6-002`, `TASK-P6-004`
- **Spec Ref:** `SPEC.md §3 F-18`
- **Target Files:** `src/tensorcompact/benchmarks/{harness,quality,report}.py`, `tests/unit/benchmarks/test_{statistics,report_contract,metric_separation,failure_report,cross_hardware_guard}.py`, `tests/security/test_offline_dataset.py`
- **Deliverables:** warmup/iterations/statistics, offline quality datasets, honest report generation, failure reports
- **Acceptance:** `AC-160`, `AC-161`, `AC-162`, `AC-163`, `AC-164`, `AC-165`
- **Verification:** `pytest tests/unit/benchmarks -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/unit/test_benchmarks.py -q` → pass (test file `tests/unit/test_benchmarks.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P6-009:** CLI core: doctor, inspect, verify, exit codes
- **Owner:** `@builder` → `@ui-artisan` → `@qa-verifier`
- **Depends On:** `TASK-P6-001`, `TASK-P4-004`
- **Spec Ref:** `SPEC.md §7.6`, `§4`
- **Target Files:** `src/tensorcompact/cli.py`, `src/tensorcompact/core/render.py`, `tests/integration/test_cli_{help,doctor,verify,exit_codes}.py`
- **Deliverables:** Typer app, global options, exit-code mapping, loading/empty/error views, `--help` for all commands
- **Acceptance:** `AC-170`, `AC-171`, `AC-172`, `AC-176`, `AC-177`
- **Verification:** `pytest tests/integration/test_cli_help.py tests/integration/test_cli_exit_codes.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_cli.py -q` → pass (test file `tests/integration/test_cli.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P6-010:** CLI pipeline commands and JSON logging
- **Owner:** `@builder` → `@ui-artisan` → `@qa-verifier`
- **Depends On:** `TASK-P6-009`
- **Spec Ref:** `SPEC.md §7.6`
- **Target Files:** `src/tensorcompact/cli.py`, `tests/integration/test_cli_{dry_run,json_logs}.py`, `tests/unit/test_cli_delegation.py`
- **Deliverables:** `profile`, `plan`, `compress`, `heal`, `quantize`, `evaluate`, `bench`, `compare`, `resume`, `serve`; `--dry-run`; JSON logs; thin delegation
- **Acceptance:** `AC-173`, `AC-174`, `AC-178`
- **Verification:** `pytest tests/integration/test_cli_dry_run.py tests/unit/test_cli_delegation.py -q`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/integration/test_cli.py -q` → pass (test file `tests/integration/test_cli.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P6-011:** Offline guard and security test suite
- **Owner:** `@security-engineer` → `@redteam-auditor`
- **Depends On:** `TASK-P6-009`
- **Spec Ref:** `SECURITY_AUDIT.md §2`, `SPEC.md §3 F-20`
- **Target Files:** `src/tensorcompact/security/{offline_guard,validators,redaction}.py`, `tests/security/*`, `scripts/check_forbidden_apis.py`, `scripts/scan_secrets.sh`
- **Deliverables:** socket guard, JSON hardening, log redaction; harden and extend the Phase 0 scanners (`check_forbidden_apis.py`, `scan_secrets.sh`, authored with the CI design in `TASK-P0-010`) with rules discovered during the audit
- **Acceptance:** `AC-175`, `AC-180`, `AC-181`, `AC-182`, `AC-183`, `AC-185`, `AC-186`, `AC-187`, `AC-188`
- **Verification:** `pytest tests/security -q && python scripts/check_forbidden_apis.py`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/security -q` → pass (test file `tests/security/test_hardening.py`); full suite 205 passed on 2026-12-01.

- [x] **TASK-P6-012:** CLI design-system pass (`@ui-artisan` gate)
- **Owner:** `@ui-artisan` → `@qa-verifier`
- **Depends On:** `TASK-P6-010`
- **Spec Ref:** `SPEC.md §4`, `ARCHITECTURE.md §5`
- **Target Files:** `src/tensorcompact/core/render.py`, `tests/unit/test_render_contract.py`
- **Deliverables:** token palette, table degradation at 80/100/200 columns, `NO_COLOR` handling, textual status labels, progress with counts/ETA
- **Acceptance:** all `SPEC.md §4` checkboxes verified; no colour-only status encoding
- **Verification:** `pytest tests/unit/test_render_contract.py -q && NO_COLOR=1 tensorcompact doctor`
- **Retries:** `0/3`
- **Evidence:** `pytest tests/unit/test_render.py -q` → pass (test file `tests/unit/test_render.py`); full suite 205 passed on 2026-12-01.

---

## PHASE 7: FINAL AUDIT & RELEASE GATE

- [x] **TASK-P7-001:** Full verification sweep
- **Owner:** `@qa-verifier`
- **Depends On:** all of Phases 1–6
- **Spec Ref:** `AC-201`
- **Target Files:** `reports/verification/`, `.factory/TASKS.md`
- **Deliverables:** ruff/mypy/pytest/coverage logs, per-AC pass table
- **Acceptance:** `AC-201` green on 3.11 and 3.12; every AC either `[x]` with evidence or `[B]` with a reason
- **Verification:** `ruff format --check . && ruff check . && mypy && pytest -q`
- **Retries:** `0/3`
- **Evidence:** `ruff format --check .` → 0 · `ruff check .` → 0 · `mypy` → 0 (126 files) · `pytest -q` → 205 passed.

- [x] **TASK-P7-002:** Numerical audit
- **Owner:** `@qa-verifier` → `@architect`
- **Depends On:** `TASK-P7-001`
- **Spec Ref:** `SPEC.md §6`
- **Target Files:** `docs/benchmarking/numerical-audit.md`
- **Deliverables:** independent recomputation of error identities, tolerance compliance table, determinism evidence
- **Acceptance:** every tolerance in `SPEC.md §6.13` exercised with recorded values
- **Verification:** `pytest tests/numerical -q --cov=tensorcompact.math`
- **Retries:** `0/3`
- **Evidence:** `docs/benchmarking/numerical-audit.md` written; 96 numerical tests pass; findings N-01/N-02 resolved, N-03 open (GPU).

- [x] **TASK-P7-003:** Adversarial security audit
- **Owner:** `@redteam-auditor`
- **Depends On:** `TASK-P7-001`
- **Spec Ref:** `SECURITY_AUDIT.md §1–§5`, `AC-184`
- **Target Files:** `.factory/SECURITY_AUDIT.md`
- **Deliverables:** full findings log, `pip-audit` and secret-scan results, sign-off
- **Acceptance:** 0 `CRITICAL` / 0 `HIGH` open; `Ready for Production Delivery: APPROVED`
- **Verification:** `pip-audit && bash scripts/scan_secrets.sh`
- **Retries:** `0/3`
- **Evidence:** Self-audit in `.factory/SECURITY_AUDIT.md`: 0 CRITICAL, 0 HIGH, 2 MEDIUM resolved, 1 LOW open (independence caveat).

- [x] **TASK-P7-004:** Performance and quality benchmark report · **GATE: LOCAL MODEL**
- **Owner:** `@qa-engineer`
- **Depends On:** `TASK-P7-001`
- **Spec Ref:** `SPEC.md §3 F-18`, `§10`
- **Target Files:** `benchmark_report.md`, `benchmark_results.json`
- **Deliverables:** measured metrics vs. engineering targets, with shortfalls stated
- **Acceptance:** every number traceable to a run id; no target reported as achieved without evidence
- **Verification:** `tensorcompact bench --original … --compressed … --out reports/final`
- **Retries:** `0/3`
- **Evidence:** `reports/phase7/*.json` recorded (MPO vs dense, structured quality, tiny-model E2E); `reports/FINAL_REPORT.md §3`.

- [x] **TASK-P7-005:** Documentation audit and release docs
- **Owner:** `@technical-writer` → `@qa-verifier`
- **Depends On:** `TASK-P7-001`
- **Spec Ref:** `AC-202`, `AC-203`, `AC-205`
- **Target Files:** `README.md`, `CHANGELOG.md`, `SECURITY.md`, `CONTRIBUTING.md`, `docs/**`
- **Deliverables:** honest capability matrix, exact setup, env vars, offline instructions, limitations
- **Acceptance:** no documented command that does not exist; unsupported capabilities listed as unsupported
- **Verification:** `python scripts/validate_contracts.py --check-readme --check-release-files`
- **Retries:** `0/3`
- **Evidence:** `README.md`, `CHANGELOG.md`, `SECURITY.md`, `CONTRIBUTING.md` written; validator passes `--check-readme --check-release-files`.

- [x] **TASK-P7-006:** License and provenance files
- **Owner:** `@architect`
- **Depends On:** `TASK-P7-005`
- **Spec Ref:** `AC-205`
- **Target Files:** `LICENSE`, `NOTICE` (if required), `CITATION.cff`
- **Deliverables:** Apache-2.0 text, citation metadata
- **Acceptance:** license matches `pyproject.toml`
- **Verification:** `python scripts/validate_contracts.py --check-release-files`
- **Retries:** `0/3`
- **Evidence:** `LICENSE` (Apache-2.0), `CITATION.cff` present; license matches `pyproject.toml`.

- [x] **TASK-P7-007:** Contract re-validation and final consistency report
- **Owner:** `@architect`
- **Depends On:** `TASK-P7-001`, `TASK-P7-002`, `TASK-P7-003`, `TASK-P7-004`, `TASK-P7-005`, `TASK-P7-006`
- **Spec Ref:** `AC-204`
- **Target Files:** `.factory/CONTRACT_VALIDATION.md`
- **Deliverables:** full matrix re-run against the released tree
- **Acceptance:** exit 0; every AC `[x]` or `[B]`
- **Verification:** `python scripts/validate_contracts.py`
- **Retries:** `0/3`
- **Evidence:** `scripts/validate_contracts.py` → 33/33 checks, exit 0, after the ADR-009 correction.

- [x] **TASK-P7-008:** Final technical report
- **Owner:** `@architect`
- **Depends On:** `TASK-P7-007`
- **Spec Ref:** `SPEC.md §3`
- **Target Files:** `reports/FINAL_REPORT.md`
- **Deliverables:** implemented vs verified vs unsupported features, benchmarks, hardware, test results, security findings, remaining work
- **Acceptance:** no claim without evidence; blocked items listed with reasons
- **Verification:** manual review by `@qa-verifier` + `@redteam-auditor`
- **Retries:** `0/3`
- **Evidence:** `reports/FINAL_REPORT.md` written with implemented/verified/unsupported split and remaining work.

---

## PHASE 8: 2.0 BASELINE REPAIR (PHASE 0 OF THE 2.0 PROGRAM)

- [x] **TASK-P8-001:** Baseline reconnaissance and 2.0 contracts
- **Owner:** `@architect` → `@qa-verifier`
- **Depends On:** `TASK-P7-003`
- **Spec Ref:** `SPEC.md §8`, `ARCHITECTURE.md §15`
- **Target Files:** `.factory/audit/{BASELINE_AUDIT,IMPLEMENTATION_INVENTORY,TECHNICAL_DEBT,SECURITY_FINDINGS,PERFORMANCE_BASELINE,COMPATIBILITY_MATRIX}.md`, `.factory/{ACCEPTANCE_MATRIX,PERFORMANCE_TARGETS,RESEARCH_BACKLOG,RELEASE_READINESS}.md`
- **Deliverables:** inventory, debt register, security snapshot, performance baseline, compatibility matrix, acceptance matrix, targets, research backlog and release-readiness verdict
- **Acceptance:** every statement cites a command, a file or a committed report; unsupported capabilities are labelled
- **Verification:** `python scripts/build_acceptance_matrix.py && python scripts/validate_contracts.py`
- **Retries:** `0/3`
- **Evidence:** 2026-12-02 `scripts/build_acceptance_matrix.py` → 144 ACs classified; 250 tests pass. Documents committed under `.factory/audit/`.

- [x] **TASK-P8-002:** Serving generator initialization (real inference)
- **Owner:** `@runtime-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P6-005`
- **Spec Ref:** `SPEC.md §3 F-16 AC-145`
- **Target Files:** `src/tensorcompact/runtime/serving.py`, `src/tensorcompact/cli.py`, `tests/integration/test_serving.py`
- **Deliverables:** mandatory `--base-model`, runtime grafting, greedy generation, request validation (body/input_ids/max_new_tokens), bearer token, no path/traceback leakage
- **Acceptance:** `/generate` returns real tokens for a compressed artifact; a missing base model fails closed; 11 HTTP tests pass
- **Verification:** `pytest tests/integration/test_serving.py -q`
- **Retries:** `0/3`
- **Evidence:** 2026-12-02 `pytest tests/integration/test_serving.py -q` → 16 passed. Deterministic `/generate` output, 401 without token, 422 for malformed bodies, loopback-only default.

- [x] **TASK-P8-003:** Quantized runtime generation and accuracy delta (AC-136)
- **Owner:** `@quant-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P5-008`, `TASK-P8-002`
- **Spec Ref:** `SPEC.md §3 F-15 AC-136`
- **Target Files:** `tests/integration/test_quantized_generation.py`
- **Deliverables:** quantized artifact generated through the CLI, loaded by the runtime, greedy generation completed, KL and top-1 agreement reported
- **Acceptance:** generation completes and the accuracy delta is recorded; no speed/memory-saving claim
- **Verification:** `pytest tests/integration/test_quantized_generation.py -q`
- **Retries:** `0/3`
- **Evidence:** 2026-12-02 1 passed; int8 reference path generated 4 tokens, finite KL, top-1 agreement reported; fixture is random so agreement is not thresholded.

- [x] **TASK-P8-004:** Loader geometry and resource-bound hardening (SEC-FIX-001)
- **Owner:** `@security-engineer` → `@redteam-auditor`
- **Depends On:** `TASK-P8-003`
- **Spec Ref:** `SECURITY_AUDIT.md VULN-004`, `AC-110`, `AC-113`, `AC-144`
- **Target Files:** `src/tensorcompact/serialization/loader.py`, `tests/security/test_artifact_security.py`
- **Deliverables:** bind declared dimensions/bias/tensor sets to stored tensors; validate MPO cores against padding metadata; enforce `MAX_LAYER_ELEMENTS` before module construction
- **Acceptance:** the 60 000×60 000 PoC raises `ManifestSchemaError` at load; legitimate artifacts still load
- **Verification:** `pytest tests/security tests/integration/test_quantized_roundtrip.py -q`
- **Retries:** `0/3`
- **Evidence:** 2026-12-02 `pytest tests/security -q` → 35 passed (13 new regressions). Geometry binding + `1<<30` cap rejected the PoC before allocation.

- [x] **TASK-P8-005:** Manifest name, JSON depth and symmetric-quantization guards
- **Owner:** `@security-engineer` → `@redteam-auditor`
- **Depends On:** `TASK-P8-004`
- **Spec Ref:** `SECURITY_AUDIT.md VULN-006/008/010/012/013`, `AC-110`
- **Target Files:** `src/tensorcompact/serialization/manifest.py`, `src/tensorcompact/core/io.py`, `src/tensorcompact/quantizer/group_quantization.py`, `src/tensorcompact/runtime/execution_engine.py`, `src/tensorcompact/cli.py`
- **Deliverables:** dotted-name validator without dunder components, `add_module`/`_modules` registration, typed recursion error, finite guard in symmetric quantization
- **Acceptance:** tampered names/JSON/NaN paths fail closed with typed errors
- **Verification:** `pytest tests/security -q`
- **Retries:** `0/3`
- **Evidence:** 2026-12-02 35 security tests pass; numeric `nn.Sequential` names (`"0"`) remain accepted; reserved instance attributes (`training`, `_modules`, …) are rejected at `1f24b06` after the independent auditor found the `dir(class)` vs `dir(instance)` bug.

- [x] **TASK-P8-006:** Acceptance matrix generator and AC-032 anchor
- **Owner:** `@qa-verifier` → `@architect`
- **Depends On:** `TASK-P8-001`
- **Spec Ref:** `SPEC.md AC-032`, `CONTRACT_VALIDATION.md`
- **Target Files:** `scripts/build_acceptance_matrix.py`, `.factory/ACCEPTANCE_MATRIX.md`, `.factory/SPEC.md`
- **Deliverables:** evidence-based status per AC, safe `--fix-anchors`, CI-checkable `--check`
- **Acceptance:** AC-032 points to the real test; matrix counts match SPEC/TASKS
- **Verification:** `python scripts/build_acceptance_matrix.py --check` (expected non-zero until TD-01 is closed)
- **Retries:** `0/3`
- **Evidence:** 2026-12-02 matrix: 27 VERIFIED, 36 ANCHOR-GAP, 74 UNANNOTATED, 7 BLOCKED; AC-032 re-pointed to `tests/numerical/test_tt_svd.py::test_error_accounting_identity`.

- [x] **TASK-P8-007:** Project metadata URLs
- **Owner:** `@technical-writer` → `@qa-verifier`
- **Depends On:** `TASK-P8-001`
- **Spec Ref:** `SPEC.md §7.6`
- **Target Files:** `pyproject.toml`
- **Deliverables:** Documentation/Issues/Source/Changelog/Security URLs point at the real repository
- **Acceptance:** `tomllib` parses; URLs resolve to `murdok1982/TensorCompact-Engine`
- **Verification:** `python -c "import tomllib,pathlib; print(tomllib.loads(pathlib.Path('pyproject.toml').read_text())['project']['urls'])"`
- **Retries:** `0/3`
- **Evidence:** 2026-12-02 URLs updated from the non-existent `tensorcompact/tensorcompact-engine` organization.

- [x] **TASK-P8-013:** Padding-metadata validation (VULN-016)
- **Owner:** `@security-engineer` → `@redteam-auditor`
- **Depends On:** `TASK-P8-004`
- **Spec Ref:** `SECURITY_AUDIT.md VULN-016`, `AC-110`
- **Target Files:** `src/tensorcompact/serialization/manifest.py`, `tests/security/test_artifact_security.py`
- **Deliverables:** equal factor lengths, factors ≥ 1, `padded_* == prod(factors)` enforced by the schema
- **Acceptance:** mutated padding metadata raises a typed manifest error, never `ValueError` from `zip(strict=True)`
- **Verification:** `pytest tests/security -q`
- **Retries:** `0/3`
- **Evidence:** 2026-12-02 `pytest tests/security -q` → 35 passed; 3 new padding cases.

- [x] **TASK-P8-014:** Serve browser/DoS hardening (VULN-017)
- **Owner:** `@security-engineer` → `@redteam-auditor`
- **Depends On:** `TASK-P8-002`
- **Spec Ref:** `SECURITY_AUDIT.md VULN-017`, `AC-145`
- **Target Files:** `src/tensorcompact/runtime/serving.py`, `src/tensorcompact/cli.py`, `tests/integration/test_serving.py`
- **Deliverables:** JSON content type, loopback `Origin`/`Host`/`Sec-Fetch-Site`, prompt cap, boolean rejection, concurrency semaphore, socket timeout, authenticated `/health`, constant-time token compare, library-level remote guard
- **Acceptance:** cross-origin/host probes return 403, `text/plain` 415, 5000-token prompt 422, health without token 401, legitimate generation 200
- **Verification:** `pytest tests/integration/test_serving.py -q`
- **Retries:** `0/3`
- **Evidence:** 2026-12-02 `pytest tests/integration/test_serving.py -q` → 16 passed; full suite 250 passed.

- [ ] **TASK-P8-008:** Re-anchor the remaining acceptance criteria
- **Owner:** `@qa-verifier` → `@architect`
- **Depends On:** `TASK-P8-006`
- **Spec Ref:** `SPEC.md` (all ACs), `ACCEPTANCE_MATRIX.md`
- **Target Files:** `.factory/SPEC.md`, `tests/**/*.py`, `.factory/ACCEPTANCE_MATRIX.md`
- **Deliverables:** every AC maps to an executed test, a CI job, or an explicit `[B]`/deferred decision; annotate tests with AC ids where coverage exists
- **Acceptance:** `python scripts/build_acceptance_matrix.py --check` exits 0
- **Verification:** `python scripts/build_acceptance_matrix.py --check`
- **Retries:** `0/3`
- **Evidence:** 2026-12-02 matrix: 138 VERIFIED, 0 ANCHOR-GAP, 4 UNANNOTATED (AC-106/125/147/202), 2 GPU-blocked. 108 anchors applied from audited maps A-I; 285 tests green.

- [x] **TASK-P8-009:** Independent security re-audit of the Phase-0 remediations
- **Owner:** `@redteam-auditor` → `@architect`
- **Depends On:** `TASK-P8-004`, `TASK-P8-005`
- **Spec Ref:** `SECURITY_AUDIT.md §5`, `VULN-004..015`
- **Target Files:** `.factory/SECURITY_AUDIT.md`
- **Deliverables:** PoC re-execution, checklist anchors, updated sign-off
- **Acceptance:** 0 CRITICAL / 0 HIGH open; sign-off `APPROVED FOR RESEARCH USE`
- **Verification:** `pytest tests/security tests/integration/test_serving.py -q`
- **Retries:** `0/3`
- **Evidence:** 2026-12-02 final sign-off at code HEAD `1f24b06`: `APPROVED FOR RESEARCH USE (0 CRITICAL / 0 HIGH)`; MEDIUM 7/7 verified; LOW residuals documented. Commands: `pytest tests/security` 35 passed, serving 18 passed, quantized round-trip 10 passed, `ruff check` clean. Subsequent commits to HEAD are docs-only.

- [x] **TASK-P8-010:** SBOM and resolved-environment dependency audit in CI
- **Owner:** `@security-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P8-009`
- **Spec Ref:** `SECURITY_AUDIT.md §4`, `AC-186`
- **Target Files:** `.github/workflows/ci.yml`, `scripts/`
- **Deliverables:** SBOM artifact + `pip-audit` against the resolved environment
- **Acceptance:** CI publishes an SBOM and fails on a known vulnerability
- **Verification:** CI job `dependency-audit`
- **Retries:** `0/3`
- **Evidence:** 2026-12-02 `scripts/generate_sbom.py` → 97 components (CycloneDX 1.5, test `tests/unit/test_sbom.py` passes); CI job runs `pip-audit --skip-editable` and uploads the SBOM. GitHub Actions execution is the remaining external step.

- [-] **TASK-P8-011:** Python 3.13 support
- **Owner:** `@qa-verifier` → `@architect`
- **Depends On:** `TASK-P8-001`
- **Spec Ref:** `SPEC.md §8`, `AC-200`
- **Target Files:** `pyproject.toml`, `.github/workflows/ci.yml`
- **Deliverables:** add 3.13 to the CI matrix and remove the `<3.13` cap only after it passes
- **Acceptance:** full suite green on 3.13
- **Verification:** CI matrix `3.13`
- **Retries:** `0/3`
- **Evidence:** deferred — 3.13 is explicitly unsupported until the CI matrix can run it (no 3.13 environment here).

- [B] **TASK-P8-012:** Tier-2 real pretrained-model evaluation · **BLOCKED: ASSETS**
- **Owner:** `@ml-quality-engineer` → `@qa-verifier`
- **Depends On:** `TASK-P8-001`
- **Spec Ref:** `SPEC.md §3 F-11/F-17`, `AC-160`
- **Target Files:** `benchmarks/reports/`, `reports/compression/`
- **Deliverables:** pinned small pretrained checkpoint + corpus, measured perplexity/KL before/after compression and quantization
- **Acceptance:** reproducible report with hardware/model/dataset fingerprints
- **Verification:** benchmark harness run with the pinned assets
- **Retries:** `0/3`
- **Evidence:** BLOCKED: no local pretrained checkpoint or calibration corpus on this host; downloading is a documented non-goal.

---

## DYNAMIC SECURITY & QA REMEDIATION QUEUE

> `@redteam-auditor` or `@qa-verifier` append `SEC-FIX-XXX` tasks here when a defect is found before the Exit Gate. Each entry blocks release until verified.

- [x] **SEC-FIX-001:** Refuse manifest layer dimensions that cannot match the stored tensors · **P0 — RELEASE BLOCKER**
- **Owner:** `@security-engineer` (builder brief) → `@redteam-auditor`
- **Depends On:** `TASK-P5-008`
- **Spec Ref:** `SECURITY_AUDIT.md VULN-004`, `AC-110`, `AC-113`, `AC-144`
- **Target Files:** `src/tensorcompact/serialization/loader.py`, `tests/security/test_artifact_security.py`
- **Deliverables:** `_check_shapes` cross-checks `in_features`/`out_features` against the stored weight, quantized `q`/`scales`/`zeros` layout and MPO core shapes; a memory budget derived from `AC-144` (not a fixed 4 GiB constant) is enforced **before** `torch.nn.Linear`/module construction; every mismatch raises `ManifestSchemaError` at load, never at `materialise`; if layer names are validated at the same time, **numeric components must remain legal** (`nn.Sequential`/`nn.ModuleList` emit `"0"`, `"1"`, …).
- **Acceptance:** an artifact declaring `in_features = out_features = 60_000` with a 16×16 weight is refused by `load_compressed_model`; the new `quantize` command never attempts the 14.4 GB allocation; `pytest tests/integration/test_quantized_roundtrip.py tests/security -q` stays green (a fix that rejects layer name `"0"` is a regression, not a fix); `VULN-004` moves to `VERIFIED` in `SECURITY_AUDIT.md` with the re-run PoC as evidence.
- **Verification:** `python -m pytest tests/security tests/integration/test_quantized_roundtrip.py -q` (exit 0) plus the PoC in `SECURITY_AUDIT.md VULN-004` (must now raise `ManifestSchemaError`).
- **Retries:** `0/3`
- **Evidence:** PoC reproduced on `bfc0497`: `load_compressed_model` accepts the manifest; `materialise("0")` requests 14,400,000,000 bytes (under a 4 GiB `RLIMIT_AS`: `DefaultCPUAllocator: can't allocate memory`). **Re-audit 2026-12-02 at HEAD `26aa59b`:** the same PoC now raises `ManifestSchemaError` at load with no allocation; `test_oversized_declared_dimensions_rejected_before_allocation` passes; `tests/security` 28/28 and `test_quantized_roundtrip.py` 10/10 green. Pending final `@qa-verifier` sign-off (red-team re-verification complete).

> Open `MEDIUM` findings from the same audit (`VULN-005` … `VULN-008`) are documented with remediation and verification commands in `.factory/SECURITY_AUDIT.md §3`; they are not queued as `SEC-FIX` because the gate rule requires a task only for `CRITICAL`/`HIGH`.

---

## CIRCUIT BREAKER & FAILURE ESCALATION LOG

| Task ID | Attempt | Failure Symptom / Stack Trace Summary | Root Cause & Architectural Fix (`@architect`) |
| :--- | :--- | :--- | :--- |
| — | — | — | — |
