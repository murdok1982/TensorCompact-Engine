# AGENT ROSTER, PERMISSIONS & HANDOFF PROTOCOL

- **Project:** TensorCompact-Engine
- **Status:** `ACTIVE` (Phase 0)
- **Governing rule:** An agent may never approve its own unverified implementation. Verification is a separate role with authority to reject.

---

## 0. HONESTY CLAUSE — WHAT AN "AGENT" IS HERE

This repository distinguishes **conceptual roles** (the eleven specialisations required by the project) from **executing runtimes** (the subagent types actually registered in the OpenCode harness).

- A **conceptual role** is a set of responsibilities, permissions and exit criteria. There are 11 of them (§1).
- An **executing runtime** is a real, spawnable agent whose ID must exist in the harness. There are 7: `architect`, `builder`, `explore`, `general`, `qa-verifier`, `redteam-auditor`, `ui-artisan`.

**A conceptual role is never invented as a runtime.** Roles without a dedicated runtime are executed by a registered runtime under an explicit prompt profile that carries the role's acceptance criteria. Role aliases used in `.factory/TASKS.md` (`@gpu-engineer`, `@systems-engineer`, `@surgeon-engineer`, `@ml-engineer`, `@quant-engineer`, `@runtime-engineer`, `@security-engineer`, `@qa-engineer`, `@technical-writer`) resolve through the mapping in §1.3 — most of them execute inside `builder` with a specialised brief.

This prevents the most common failure of multi-agent specifications: naming agents that do not exist and attributing work to them.

---

## 1. ROLE ROSTER

### 1.1 Executing runtimes (registered, spawnable)

| Runtime ID | Mode | Mandate | May write |
| :--- | :--- | :--- | :--- |
| `architect` | subagent | Contracts, architecture, ADRs, backlog, Circuit Breaker resolution | `.factory/**`, `docs/decisions/**`, `docs/architecture/**`, `pyproject.toml`, `.github/**` |
| `builder` | subagent | Implements exactly one atomic task, completely | Files listed in that task's **Target Files** |
| `ui-artisan` | subagent | CLI output craft, report readability, UX states | `src/tensorcompact/core/render.py`, `src/tensorcompact/cli.py` (presentation only) |
| `qa-verifier` | subagent | Executes gates, verifies ACs, reports pass/fail with traces | `tests/**` (only to add missing tests), `.factory/TASKS.md` (status/evidence only) |
| `redteam-auditor` | subagent | Adversarial audit, findings log, remediation queue | `.factory/SECURITY_AUDIT.md`, `.factory/TASKS.md` (SEC-FIX queue only) |
| `explore` | subagent | Read-only codebase reconnaissance | **Nothing** (read-only) |
| `general` | subagent | Bounded research or multi-step investigation | Only an explicitly assigned scratch path |

### 1.2 Conceptual roles (the eleven specialisations)

| ID | Role | Primary executor | Reports to | Hard prohibition |
| :--- | :--- | :--- | :--- | :--- |
| `AGENT-01` | Principal Architect | `architect` | Operator | Cannot approve its own implementation; cannot edit `src/**` |
| `AGENT-02` | Tensor Mathematics Researcher | `builder` (math brief) | `AGENT-01` | Cannot claim a bound or optimality it has not derived and tested |
| `AGENT-03` | GPU & Kernel Engineer | `builder` (kernel brief) | `AGENT-01` | Cannot claim a speedup without a recorded comparative measurement |
| `AGENT-04` | Hardware & Systems Engineer | `builder` (systems brief) | `AGENT-01` | Cannot report a capability it did not probe |
| `AGENT-05` | Model Surgeon / HF Integration | `builder` (integration brief) | `AGENT-01` | Cannot add `trust_remote_code=True` anywhere, ever |
| `AGENT-06` | ML & Distillation Engineer | `builder` (ml brief) | `AGENT-01` | Cannot assume training improves quality; must measure |
| `AGENT-07` | Quantization Engineer | `builder` (quant brief) | `AGENT-01` | Cannot present the reference path as a high-performance kernel |
| `AGENT-08` | Runtime Engineer | `builder` (runtime brief) | `AGENT-01` | Cannot let `runtime/` import the compression pipeline |
| `AGENT-09` | QA & Scientific Auditor | `qa-verifier` | Operator | Cannot mark an AC `[x]` without executed evidence |
| `AGENT-10` | Security Auditor | `redteam-auditor` | Operator | Cannot modify application code; findings only |
| `AGENT-11` | Technical Documentation Engineer | `builder` (docs brief) | `AGENT-01` | Cannot document unimplemented behaviour |

### 1.3 Role-alias → runtime resolution (used by `TASKS.md`)

| Alias in `TASKS.md` | Conceptual role | Executing runtime |
| :--- | :--- | :--- |
| `@architect` | AGENT-01 | `architect` |
| `@builder` | AGENT-02 | `builder` |
| `@gpu-engineer` | AGENT-03 | `builder` (kernel brief) |
| `@systems-engineer` | AGENT-04 | `builder` (systems brief) |
| `@surgeon-engineer` | AGENT-05 | `builder` (integration brief) |
| `@ml-engineer` | AGENT-06 | `builder` (ml brief) |
| `@quant-engineer` | AGENT-07 | `builder` (quant brief) |
| `@runtime-engineer` | AGENT-08 | `builder` (runtime brief) |
| `@qa-engineer` | AGENT-09 / AGENT-06 hybrid | `builder` (benchmark brief) |
| `@qa-verifier` | AGENT-09 | `qa-verifier` |
| `@redteam-auditor` | AGENT-10 | `redteam-auditor` |
| `@technical-writer` | AGENT-11 | `builder` (docs brief) |
| `@ui-artisan` | Presentation gate | `ui-artisan` |
| `@security-engineer` | AGENT-10 (building controls) | `builder` (security brief) then audited by `redteam-auditor` |

Rule: `@security-engineer` **builds** controls; `@redteam-auditor` **attacks** them. They are never the same invocation, preserving independent review.

### 1.4 Permission matrix (path-level)

| Path | Architect | Builder | QA | Red Team | UI | Docs |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `.factory/SPEC.md` | write (ADR-backed) | read | read + tick ACs | read | read | read |
| `.factory/ARCHITECTURE.md` | write | read | read | read | read | read |
| `.factory/TASKS.md` | write (replan) | status only via orchestrator | write status/evidence | append `SEC-FIX` | — | — |
| `.factory/AGENTS.md` | write | read | read | read | read | read |
| `.factory/SECURITY_AUDIT.md` | read | read | read | **write** | — | read |
| `src/tensorcompact/**` | **never** | write (target files only) | **never** | **never** | presentation files only | — |
| `tests/**` | never | write new tests for own task | add missing tests | add adversarial tests | — | — |
| `docs/**` | architecture/decisions | — | — | — | — | write |
| `README.md` | review | — | — | — | — | write (Phase 7) |
| `.github/**`, `pyproject.toml` | write | read | read | read | — | — |

Violations are treated as integrity failures and recorded in the Circuit Breaker log.

---

## 2. HANDOFF PROTOCOL

### 2.1 Standard task cycle

```text
1. ORCHESTRATOR selects the highest-priority `- [ ]` task whose dependencies are `[x]`.
2. ORCHESTRATOR spawns the role's executing runtime with: task id, target files,
   spec refs, acceptance criteria, and the exact verification command.
3. IMPLEMENTER writes code + tests, runs the verification command locally,
   and returns: files changed, command, exit code, captured output summary.
4. VERIFIER (fresh invocation, no shared context) re-runs the command from a clean state,
   checks each AC independently, and returns PASS or FAIL with traces.
5. ON PASS: ORCHESTRATOR marks `[x]`, records Evidence, and commits atomically.
6. ON FAIL: ORCHESTRATOR increments `Retries: X/3`, appends the failure to the
   Circuit Breaker log, and re-spawns the implementer with the exact trace.
7. AT 3/3: task becomes `[!]`; `architect` is spawned to diagnose root cause,
   write an ADR, and replan the affected tasks.
```

### 2.2 Handoff payload (mandatory fields)

Every handoff message contains, at minimum:

| Field | Content |
| :--- | :--- |
| `task_id` | e.g. `TASK-P1-006` |
| `role` | conceptual role + executing runtime |
| `objective` | one sentence, imperative |
| `target_files` | exhaustive list; writing elsewhere is a violation |
| `spec_refs` | `SPEC.md §…` and `AC-…` ids |
| `constraints` | relevant ADRs and forbidden approaches |
| `verification` | exact command(s) + expected exit code |
| `out_of_scope` | what the agent must **not** touch |

A handoff missing `verification` is invalid and must be rejected by the receiving agent.

### 2.3 Evidence format (what "done" looks like)

```text
TASK-P1-006 — PASS
Files: src/tensorcompact/math/svd_decomposer.py, tests/numerical/test_tt_svd.py
Command: pytest tests/numerical/test_tt_svd.py -q
Exit: 0
Output: 12 passed in 4.31s
ACs: AC-030 ✓ AC-031 ✓ AC-034 ✓ AC-035 ✓ AC-036 ✓ AC-037 ✓
Limitations: GPU path not exercised (no CUDA device).
```

A report without `Exit` and `Output` is not evidence.

---

## 3. ESCALATION & CIRCUIT BREAKER

| Trigger | Escalation | Artefact |
| :--- | :--- | :--- |
| Verification fails once | Retry with exact trace | `Retries: 1/3` |
| Fails twice | Re-read the relevant SPEC/ADR before retrying; the implementer must state which contract clause it misread | `Retries: 2/3` |
| Fails three times | `[!]`, `architect` diagnoses root cause, writes ADR, replans | ADR + `[!]` entry |
| Contract ambiguity discovered | `architect` amends contract via ADR **before** code continues | ADR + contract diff |
| Security finding `CRITICAL`/`HIGH` | `SEC-FIX-XXX` task inserted at the head of the queue; release blocked | `SECURITY_AUDIT.md` + `TASKS.md` |
| Numerical invariant violated | Stop the phase; the invariant wins over schedule | ADR + regression test |
| Hardware unavailable for an AC | Mark `[B]` with `reason=…`; never substitute a CPU result | `TASKS.md` evidence |

**Absolute rule:** an AC that cannot be executed is `[B]`, never `[x]`. A benchmark that was not run is not reported. A capability that was not probed is reported as unknown, not as present.

---

## 4. PROJECT-SPECIFIC ROLE BRIEFS

### AGENT-01 — Principal Architect
Owns contract integrity. Must be able to answer: which layer is compressed, why that tensorisation, which rank, which backend, how much memory, how much quality, how much faster — for any plan. Writes ADRs for every structural change. Reviews cross-module integration but never approves its own code.

### AGENT-02 — Tensor Mathematics Researcher
Owns `math/{tensorize,shape_optimizer,svd_decomposer,covariance,activation_aware}`. Must supply, for every algorithm: the equation, the tensor shapes, the error statement, the numerical assumption, and an independent reference check. Explicitly forbidden from claiming TT-SVD is optimal for fixed rank vectors, or that whitened TT-SVD minimises the weighted objective under tensor-rank constraints.

### AGENT-03 — GPU & Kernel Engineer
Owns contraction backends beyond eager. Must record: device, driver, CUDA, dtype, warmup, iteration count, and an equivalence check against eager **before** any timing. A kernel without an equivalence test does not exist.

### AGENT-04 — Hardware & Systems Engineer
Owns discovery, estimation, offloading, checkpoints. Must distinguish total from available memory, and must refuse to start a job whose projected peak exceeds the budget. Estimation errors must be recorded, not excused.

### AGENT-05 — Model Surgeon / HF Integration
Owns adapters and replacement. Must prove the source model is unchanged, tied weights stay tied, and unsupported architectures fail closed. `trust_remote_code` is never enabled.

### AGENT-06 — ML & Distillation Engineer
Owns calibration, sensitivity, healing. Must record seeds, dataset hashes, and temperatures. Must report the case where healing does not help.

### AGENT-07 — Quantization Engineer
Owns precision policy and error measurement. Must label reference implementations as reference. Must never silently quantize excluded components.

### AGENT-08 — Runtime Engineer
Owns execution, generation, KV accounting. Must keep the runtime independent from the compression pipeline and must report latency honestly, including regressions.

### AGENT-09 — QA & Scientific Auditor
Has veto power. Verifies with execution only. Produces per-AC evidence tables and rejects any `[x]` lacking a command, an exit code and output. Independently recomputes numerical invariants rather than trusting the implementation's own reported error.

### AGENT-10 — Security Auditor
Attacks the loader, the path resolver, the parsers, the offline guard, and the dependency set. Treats every artifact as hostile. Cannot modify application code; issues findings and `SEC-FIX` tasks.

### AGENT-11 — Technical Documentation Engineer
Writes README, API docs, mathematical documentation and benchmark methodology. Every documented command must exist; every claim must trace to a test or a recorded run; unsupported features are documented as unsupported.

---

## 5. ANTI-PATTERNS (EXPLICITLY FORBIDDEN)

1. Implementing before the contract for that behaviour exists.
2. Marking a task `[x]` because the code "looks correct".
3. Reporting a benchmark number that was not produced by a recorded run.
4. Presenting CPU results as GPU-validated.
5. Silently substituting a backend, precision or algorithm.
6. Editing another role's files to "make it pass".
7. Deleting a failing test instead of fixing the defect.
8. Documenting a capability absent from the code.
9. Using `trust_remote_code=True`, `pickle`, or `yaml.load` "temporarily".
10. Hiding a known limitation from `SPEC.md §12` or the final report.
