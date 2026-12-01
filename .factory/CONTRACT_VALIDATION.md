# CROSS-CONTRACT VALIDATION REPORT

- **Artifact type:** audit record (not a replacement for the five foundational contracts)
- **Phase:** 0 — Architectural Foundation
- **Date:** 2026-12-01
- **Validator:** `scripts/validate_contracts.py` (executable, standard library only)
- **Verdict:** **PASS** — 33/33 automated checks, 0 unresolved references, 0 dependency cycles, 0 Phase-0 rule violations
- **Reviewed contracts:** `SPEC.md` · `ARCHITECTURE.md` · `TASKS.md` · `AGENTS.md` · `SECURITY_AUDIT.md`

> This report is generated from actual command output (§7), not from a narrative summary. If the output and the prose disagree, the output wins.

---

## 1. TRACEABILITY: FEATURE → MODULE → TASK

Every functional requirement in `SPEC.md §3` must map to a real module directory and at least one atomic task. Verified mechanically for AC ownership (§2) and by construction for the table below.

| Feature | Requirement | Module(s) | Owning tasks |
| :--- | :--- | :--- | :--- |
| F-01 | Core types, config, error taxonomy | `core/` | `TASK-P1-001` |
| F-02 | Hardware discovery | `hardware/` | `TASK-P3-001` |
| F-03 | Memory / disk estimation | `hardware/`, `optimizer/` | `TASK-P3-002`, `TASK-P3-003`, `TASK-P3-004` |
| F-04 | Tensor shape optimisation | `math/` | `TASK-P1-003`, `TASK-P1-004`, `TASK-P1-005` |
| F-05 | TT-SVD / MPO decomposition | `math/` | `TASK-P1-006`, `TASK-P1-007`, `TASK-P1-011` |
| F-06 | Decomposition registry & alternatives | `math/decomposers/` | `TASK-P1-008` |
| F-07 | Activation-aware weighted decomposition | `math/` | `TASK-P1-009`, `TASK-P1-010` |
| F-08 | `MPOLinear` primitive | `math/` | `TASK-P2-001`, `TASK-P2-002`, `TASK-P2-003`, `TASK-P2-009` |
| F-09 | Contraction engine & backends | `math/`, `benchmarks/` | `TASK-P2-004` … `TASK-P2-008` |
| F-10 | Activation collection & sensitivity | `profiler/` | `TASK-P3-005` … `TASK-P3-010` |
| F-11 | Budget allocation & Pareto planning | `optimizer/` | `TASK-P3-011` … `TASK-P3-014` |
| F-12 | Model surgeon & architecture integration | `surgeon/` | `TASK-P4-005` … `TASK-P4-011` |
| F-13 | Serialization, manifest, integrity | `serialization/`, `security/` | `TASK-P4-001` … `TASK-P4-004` |
| F-14 | Healing & distillation | `healing/` | `TASK-P5-001` … `TASK-P5-004` |
| F-15 | Hybrid quantization | `quantizer/`, `runtime/` | `TASK-P5-005` … `TASK-P5-008`, `TASK-P6-005` |
| F-16 | Inference runtime | `runtime/` | `TASK-P6-003` … `TASK-P6-007` |
| F-17 | Experiment tracking & reproducibility | `experiments/` | `TASK-P6-001`, `TASK-P6-002` |
| F-18 | Benchmarks & scientific validation | `benchmarks/` | `TASK-P6-008`, `TASK-P7-004` |
| F-19 | CLI | `cli.py`, `core/render.py` | `TASK-P6-009`, `TASK-P6-010`, `TASK-P6-012` |
| F-20 | Security & local sovereignty | `security/` | `TASK-P6-011`, `TASK-P7-003` |
| F-21 | Packaging, CI, documentation | repo-wide | `TASK-P0-002`, `TASK-P0-010`, `TASK-P7-001`, `TASK-P7-005`, `TASK-P7-006` |

**Result:** 21/21 features mapped. No feature lacks a module; no module lacks a task.

---

## 2. ACCEPTANCE CRITERIA OWNERSHIP

| Metric | Value |
| :--- | :--- |
| ACs declared in `SPEC.md` | **144** |
| ACs owned by ≥ 1 task | **144** (`all 144 acceptance criteria are owned by at least one task`) |
| ACs referenced but undefined | **0** |
| Duplicate AC ids | **0** |
| ACs with a non-executable verification anchor | **0** |
| ACs with an explicit qualifier (`[H]` GPU, `[L]` local model, `[P]` performance) | 9 |

The 9 qualified ACs are not weaker criteria — they are the ones whose *evidence* depends on an environment. They will be reported as `[B] BE BLOCKED` with a reason code on hosts lacking that environment, never as verified.

---

## 3. TASK GRAPH INTEGRITY

| Check | Result |
| :--- | :--- |
| Tasks parsed | **84** |
| Phases present | **0–7 (all 8)** |
| Dangling dependency references | **0** |
| Dependency cycles | **0** (`task dependency graph is acyclic`) |
| Tasks with all mandatory fields | **84/84** |
| Status markers valid | `[ ]`, `[x]` (`[~]`, `[!]`, `[B]` reserved and documented) |
| Tasks marked `[x]` without evidence | **0** |
| Tasks marked `[x]` with "pending" evidence | **0** |

### 3.1 Phase dependency graph (declared in `ARCHITECTURE.md §15`)

```
P0 → P1 → P2 → P3 → P4 → P5 → P6 → P7
          └────→ P3
```

Verified property: every task dependency points to an earlier or equal phase, so the phase graph is a strict partial order and phases can be executed sequentially without back-edges. One violation of this property was found and fixed during this audit (§8, D-02).

---

## 4. AGENT COVERAGE

| Check | Result |
| :--- | :--- |
| Conceptual roles defined | **11** (`AGENT-01` … `AGENT-11`) |
| Registered executing runtimes documented | **7** (`architect`, `builder`, `explore`, `general`, `qa-verifier`, `redteam-auditor`, `ui-artisan`) |
| Role aliases used in `TASKS.md` | **14** |
| Aliases that fail to resolve through `AGENTS.md §1.3` | **0** |
| Aliases mapping to a non-existent runtime | **0** |
| Roles with self-approval rights | **0** (separate verification invocation enforced) |

`AGENTS.md §0` explicitly refuses to invent runtimes for roles that have none; `@gpu-engineer`, `@systems-engineer`, `@ml-engineer`, `@quant-engineer`, `@runtime-engineer`, `@surgeon-engineer`, `@security-engineer`, `@qa-engineer` and `@technical-writer` all resolve to a registered runtime under a documented brief.

---

## 5. SECURITY REQUIREMENT VERIFICATION MAP

`SECURITY_AUDIT.md §2` contains **31** checklist items. Every item is anchored to an `AC-` id, an explicit `review` step, `N/A` with a reason, or an executable script. **31 distinct ACs** are cited.

| Control family | Items | Anchors |
| :--- | :--- | :--- |
| Injection / parsing / deserialization | 6 | `AC-001`, `AC-002`, `AC-111`, `AC-114`, `AC-181`, `AC-183`, `AC-186` |
| Access control / trust boundaries | 5 | `AC-101`, `AC-107`, `AC-113`, `AC-117`, `AC-182`, + Phase 6 review for `serve` |
| Secrets / configuration / operational | 6 | `AC-003`, `AC-172`, `AC-175`, `AC-180`, `AC-185`, `AC-187` |
| File handling / resource limits / deps | 6 | `AC-013`, `AC-115`, `AC-144`, `AC-183`, `AC-184`, `AC-188` |
| Numerical & scientific integrity | 5 | `AC-071`, `AC-076`, `AC-083`, `AC-133`, `AC-150`, `AC-151`, `AC-164` |
| Explicit non-applicable (web analogues) | 3 | `N/A` with written justification |

**Sign-off state:** `BLOCKED` — correct, because no implementation exists to audit. The report does **not** claim the code is secure; it claims the verification criteria exist and are executable.

---

## 6. MATHEMATICAL CONSISTENCY AUDIT

Cross-checked that every formula appearing in `SPEC.md §6` agrees with `ARCHITECTURE.md` and with `docs/mathematical-foundations/`.

| Convention | SPEC | ARCHITECTURE | Derivation doc | Consistent |
| :--- | :--- | :--- | :--- | :--- |
| Index split (C order, `i = Σ i_k ∏_{j>k} m_j`) | §6.1 | §9.1 | `tensor-conventions.md §2` | ✅ |
| Interleaving is a permutation (copy) | §6.1 note | §9.2 item 3 | `tensor-conventions.md §3` | ✅ |
| Core layout `(r_{k-1}, m_k, n_k, r_k)`, `r_0=r_d=1` | §6.3 | §9.1 | `tt-svd-and-mpo.md §1` | ✅ |
| Error identity `‖W-W̃‖² = Σ ε_k²` | §6.4 | — | `tt-svd-error-bounds.md §2` (proof) | ✅ |
| Tolerance policy `δ = ε‖W‖/√(d-1)` | §6.4, §6.13 | — | `tt-svd-error-bounds.md §3` | ✅ |
| No optimality claim for fixed rank vectors | §6.4, §6.6 | `ADR-003` | `tt-svd-error-bounds.md §5` | ✅ |
| Padding applied in 2-D before tensorisation | §6.7 | §9.1 | `padding-equivalence.md §3` | ✅ |
| Weighted objective and matrix-case optimality | §6.8 | `ADR-004` | `weighted-svd.md §2` (proof) | ✅ |
| TT-rank case is a heuristic; regret mandatory | §6.8 | `ADR-004` | `weighted-svd.md §3` (argument) | ✅ |
| Triangular solve, never inversion | §6.8 | — | `weighted-svd.md §2` | ✅ |
| MPO forward cost model and peak memory | §6.9 | §9.2 | `tt-svd-and-mpo.md §5` | ✅ |
| No assumed speedup; `mpo_slower_than_dense` flag | §6.9, §10 | `ADR-005` | `ADR-005` | ✅ |
| Group-wise quantization bound `|w-ŵ| ≤ s/2` | §6.10 | — | `quantization-and-runtime.md §1` | ✅ |
| Distillation loss, `batchmean`, masking, top-k caveat | §6.11 | §8.3 | `activation-aware-decomposition.md` (scope) | ✅ |
| Single canonical metric definitions | §6.12 | §3 | `benchmarking/protocol.md` | ✅ |
| Determinism scope and non-promises | §6.14 | — | `determinism.md §1–§2` | ✅ |

**No contradiction found.** Two deliberate, documented *tensions* are recorded rather than hidden:

1. **TT-SVD is quasi-optimal, not optimal** — the contracts forbid the word "optimal" for fixed rank vectors (`SPEC §6.4`), even though it would read better in a README.
2. **Activation-aware whitening is optimal only for matrix ranks** — extending the claim to tensor ranks would be mathematically false and is explicitly forbidden (`SPEC §6.8`, `ADR-004`).

---

## 7. RAW VALIDATOR OUTPUT

Command:

```bash
python3.12 scripts/validate_contracts.py --verbose
```

Exit code: **0**

```text
[tree]
[tasks]
[architecture]
[agents]
[security]
[docs]
[ac-format]
[source-hygiene]
[readme]
[release]

  PASS  144 unique acceptance criteria declared
  PASS  every AC declares an executable verification anchor
  PASS  every AC verification anchor points to tests/, scripts/ or CI
  PASS  directory tree complete (31 required dirs present)
  PASS  all 5 foundational contracts exist
  PASS  no function/class definitions under src/ (Phase 0 rule respected)
  PASS  84 atomic tasks parsed
  PASS  every task declares Owner/Depends/Spec/Targets/Acceptance/Verify/Retries
  PASS  status markers valid: [' ', 'x']
  PASS  all 84 task ids referenced in prose exist
  PASS  task dependency graph is acyclic
  PASS  all 144 ACs referenced by tasks exist in SPEC.md
  PASS  all 144 acceptance criteria are owned by at least one task
  PASS  all 8 mandatory phases present
  PASS  6 Mermaid diagrams present
  PASS  mandatory architecture sections present
  PASS  all 14 module directories exist on disk
  PASS  all task target files live inside the declared tree
  PASS  11 conceptual roles defined
  PASS  all 7 registered runtimes documented
  PASS  all 14 role aliases used in TASKS.md resolve via AGENTS.md §1.3
  PASS  every alias maps to a registered runtime
  PASS  threat model + 5 mandatory sections present
  PASS  all 31 security checklist items are anchored
  PASS  31 distinct ACs cited by the security contract
  PASS  sign-off honestly reports BLOCKED for Phase 0
  PASS  8 ADRs present
  PASS  all 11 required research/math/architecture docs present
  PASS  144 ACs parsed
  PASS  no forbidden APIs (pickle / unsafe yaml / trust_remote_code / unsafe torch.load)
  PASS  all 11 README commands are declared in SPEC §7.6
  PASS  release-critical files present (LICENSE, README, pyproject, .gitignore)
  PASS  deferred to Phase 7 (documented in TASKS.md): CHANGELOG.md, SECURITY.md, CONTRIBUTING.md

All 33 checks passed.
```

### 7.1 Supporting gate evidence (executed 2026-12-01, Python 3.12.16)

| Command | Exit | Output |
| :--- | :--- | :--- |
| `ruff format --check .` | 0 | `18 files already formatted` |
| `ruff check .` | 0 | `All checks passed!` |
| `mypy` | 0 | `Success: no issues found in 18 source files` |
| `python3.12 scripts/check_forbidden_apis.py` | 0 | `OK: scanned 17 Python files, no forbidden APIs found.` |
| `bash scripts/scan_secrets.sh` | 0 | `OK: no secret patterns matched.` |
| TOML parse of `pyproject.toml` | 0 | 8 core deps · 7 extras · entry point `tensorcompact.cli:app` |
| YAML parse of `ci.yml` | 0 | 9 jobs, GPU job `workflow_dispatch`-only |

---

## 8. DISCREPANCIES FOUND DURING THIS AUDIT (AND RESOLUTION)

These were real inconsistencies in the draft contracts. Recording them is the point of this artifact.

| ID | Discrepancy | Severity | Resolution |
| :--- | :--- | :--- | :--- |
| **D-01** | `TASKS.md` claimed 110 ACs; `SPEC.md` actually defines 144. A stale count in a contract is exactly the kind of silent drift this project forbids. | Medium | Counts corrected; the validator now *measures* the count instead of trusting prose. |
| **D-02** | `TASK-P5-008` (Phase 5) depended on `TASK-P6-003` (Phase 6) for quantized generation, creating a forward edge that breaks sequential phase execution. | **High** | Split: `AC-134` (round-trip, no runtime) stays in `TASK-P5-008`; `AC-136` (quantized generation) moved to `TASK-P6-005`. Justification recorded in the task itself. |
| **D-03** | Tasks used `**Status:** [x]` instead of the mandated `- [ ]` checklist markers, which the orchestrator state machine parses. | **High** (state machine would not see progress) | All 84 tasks converted to `- [x] **TASK-…:** Title`; status is now a single source of truth (the marker). |
| **D-04** | `ruff format` (0.17) formats fenced Python blocks inside Markdown — it tried to rewrite code in `SPEC.md` and `ARCHITECTURE.md`, i.e. would silently mutate approved contract text. | **High** | `extend-exclude = [".factory", "*.md"]` added to `[tool.ruff]`, with the reason written in the config itself. |
| **D-05** | `mypy` failed with "no .py[i] files in directory 'tests'" before any test existed, which would have blocked CI from day one. | Low | `tests/conftest.py` added as typed scaffolding documenting test conventions (not an implementation test). |
| **D-06** | AC ids carrying qualifiers (`AC-017 [H]`, `AC-018 [P]`) escaped the validator's id regex, producing false "unknown AC" failures. | Medium | Regex accepts optional `[H]`/`[L]`/`[P]` qualifiers; both directions (SPEC→TASKS, TASKS→SPEC) now verified. |
| **D-07** | Range notation (`AC-180–AC-183`) hid four ACs from the ownership check. | Medium | Ranges expanded to explicit ids; a validator that cannot see an AC cannot prove it is owned. |
| **D-08** | Two security checklist items had no anchor (one pointed only at a script, one was an `N/A` note). | Low | Anchoring rule extended to `scripts/` and explicit `N/A` with justification. |
| **D-09** | `AGENTS.md` draft said "5 registered executor subagents"; the harness registers 7. Claiming agents that do not exist is the exact anti-pattern §0 forbids. | Medium | Corrected to 7, with an explicit role→runtime mapping table and a no-phantom-agent rule. |
| **D-10** | `TASK-P0-010` listed CI job names that did not exist in the workflow (`install-py311`, `security-audit`, `forbidden-apis`). | Medium | Deliverables rewritten to the actual 9 job ids, verified by parsing the YAML. |
| **D-11** | `TASK-P6-011` claimed to "author" scanners that Phase 0 already shipped. | Low | Reworded to "harden and extend"; evidence points at the Phase 0 originals. |
| **D-12** | No mechanical guard existed against "production code during Phase 0". | Medium | Validator scans `src/**` for `def`/`class` and fails if any appear. It currently passes. |

---

## 9. KNOWN GAPS CARRIED INTO PHASE 1 (DECLARED, NOT HIDDEN)

| Gap | Impact | Handling |
| :--- | :--- | :--- |
| **No CUDA device on the development host** | `AC-073` (Triton), `AC-017` (KV-cache measurement) cannot be executed | Remain `[B] hardware:cuda_unavailable`; code may be written but never marked verified |
| **No local HF model cached yet** | `AC-103`, `AC-140` (real-model E2E, runtime parity) cannot be executed | Remain `[B] local_model_absent` until a ≤ 1B model is provided |
| **Host RAM 15 GiB, no GPU** | 7B+ models are infeasible; only ≤ 1B fp32/bf16 validation is credible | Documented in `SPEC.md §9.3` and `README.md` limitations |
| **`pip-audit` not yet run** | `AC-184` needs an installed environment | Scheduled at `TASK-P7-003`; `TASK-P0-010` wires the job |
| **No CI run yet (local repo only)** | `AC-200`/`AC-201` are CI-verified criteria | Gates were executed locally instead; CI activation is the first Phase 1 action |
| **Not a git repository at start** | Provenance/precision of the Phase 0 baseline | `git init` performed; baseline committed with a design message |
| **`transformers` 5.x is a moving target** | Adapter fragility across a major version | Pinned `>=4.57,<6`; adapter tests run against both endpoints in Phase 3 |

---

## 10. CROSS-CONTRACT CONSISTENCY SIGN-OFF

| Criterion | Status |
| :--- | :--- |
| Every functional requirement maps to a module | ✅ 21/21 |
| Every module maps to tasks | ✅ 14/14 module directories |
| Every task has acceptance criteria | ✅ 84/84 |
| Every acceptance criterion is owned by a task | ✅ 144/144 |
| Every agent has clear responsibilities and permissions | ✅ 11 roles, 7 runtimes, path-level matrix |
| Every security requirement has a verification criterion | ✅ 31/31 anchored |
| All mathematical conventions are consistent | ✅ 16/16 conventions cross-checked |
| All interfaces agree across SPEC/ARCHITECTURE | ✅ SDK, plan, manifest, reports, CLI |
| All eight phases have explicit dependencies | ✅ DAG acyclic, no forward phase edges |
| No circular architectural dependency | ✅ import-law table + phase DAG |

**Verdict: `PASS` — Phase 0 exit gate satisfied. Phase 1 is *not* started; it requires explicit authorisation.**

---

## 11. REPRODUCTION

```bash
python3.12 scripts/validate_contracts.py --verbose   # 33 checks, exit 0
python3.12 scripts/validate_contracts.py --check-tasks
python3.12 scripts/check_forbidden_apis.py
bash scripts/scan_secrets.sh
```

The validator is wired into CI as the `contracts` job (`.github/workflows/ci.yml`) and runs on every push, so this report cannot silently drift from the tree.
