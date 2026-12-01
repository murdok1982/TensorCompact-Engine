# ADVERSARIAL SECURITY AUDIT REPORT

- **Audit Status:** `BLOCKED — NO IMPLEMENTATION EXISTS YET (PHASE 0)`
- **Auditor Agent:** `@redteam-auditor`
- **Target Commit / Iteration:** Phase 0 contracts (pre-implementation). No `src/**` code exists; no executable surface to attack.
- **Summary Counts:**
  - `CRITICAL`: 0
  - `HIGH`: 0
  - `MEDIUM`: 0
  - `LOW`: 0
  - *(`OPEN` findings cannot exist yet — the counters are zero because there is nothing to audit, **not** because the code is secure. This distinction is mandatory and must not be misread as a pass.)*

> **EXIT GATE RULE:** The project cannot be considered finished while any `CRITICAL` or `HIGH` finding is `OPEN`.
>
> **Honesty rule:** an audit report that claims `APPROVED` before code exists is fraudulent. This document is a **threat model + verification contract** until `TASK-P7-003` executes against a real tree.

---

## 1. ATTACK SURFACE & THREAT MODEL

### 1.1 System class

TensorCompact-Engine is a **local-first desktop/CLI tool**. There is no multi-tenant server, no user database, and no authentication system in the classic sense. The security-relevant surface is therefore **hostile input files** and **resource exhaustion**, not HTTP sessions.

The classic web checklist (cookies, IDOR, CORS, CSP) is mapped to its real analogue in §2. Items with no analogue are explicitly marked `N/A` — never silently dropped.

### 1.2 Assets (what an attacker wants)

| Asset | Why it matters | CIA impact of compromise |
| :--- | :--- | :--- |
| Local filesystem outside the workdir | Arbitrary read/write via crafted paths | **Confidentiality + Integrity** |
| Source model weights | Valuable IP; large, hard to replace | Confidentiality (exfiltration), Integrity (silent poisoning) |
| Compressed artifacts | Downstream deployment input | Integrity (backdoored model), Availability |
| GPU/CPU/RAM of the host | Crypto-mining, OOM kills, thermal damage | Availability |
| Execution context | Code execution via deserialization | **Integrity + Confidentiality + Availability** |
| Experiment provenance logs | Scientific trust | Integrity |
| Local network position | Pivot into a private LAN | Confidentiality |

### 1.3 Trust boundaries

| Boundary | Inside (trusted) | Outside (untrusted) |
| :--- | :--- | :--- |
| B1 — Artifact ingestion | the process | model directories, `manifest.json`, `config.json`, safetensors headers, tokenizer files, `generation_config.json` |
| B2 — Configuration | the process | `compression_plan.yaml`, user config files, CLI args |
| B3 — Dataset ingestion | the process | calibration/evaluation JSONL or text corpora |
| B4 — Operator console | the process | `serve` HTTP clients on `127.0.0.1` |
| B5 — Dependency supply chain | pinned versions in `pyproject.toml` | PyPI packages, their transitive native libraries |
| B6 — Extension loading | explicitly configured local modules | **everything else** — extension paths from artifacts are forbidden |

**Default posture:** anything crossing B1–B3 is hostile until validated. There is no "we just produced it" fast path: `load_compressed_model` re-verifies hashes even for in-process artifacts.

### 1.4 Attacker profiles

| # | Profile | Capability | Primary goals |
| :--- | :--- | :--- | :--- |
| A1 | Malicious model publisher | Ships a directory that looks like a model | Code execution (pickle/`auto_map`), exfiltration, backdoor |
| A2 | Malicious config/plan author | Controls YAML/JSON consumed by the tool | Path traversal, resource exhaustion, silent policy downgrade |
| A3 | Malicious dataset author | Controls calibration/eval data | Crash/DoS, poisoning of sensitivity results, memory bomb |
| A4 | Local unprivileged user (multi-user host) | Can run the CLI, can read world-readable files | Reading another user's models/logs via temp-file and permission mistakes |
| A5 | Network attacker on the LAN | Reaches an exposed `serve` port | Model extraction, prompt injection, resource exhaustion |
| A6 | Supply-chain attacker | Publishes a typosquatted/compromised dependency | Full compromise |
| A7 | Accidental insider | Runs `--online` or points at `~` | Unintended exfiltration via a network call |

### 1.5 Primary threat scenarios (design-level, pre-implementation)

| ID | Scenario | Mitigation (contract) | Verified by |
| :--- | :--- | :--- | :--- |
| T-01 | `manifest.json` points at `../../.ssh/id_rsa` | Artifact-root jail with post-symlink-resolution containment | `AC-113`, `AC-182` |
| T-02 | Artifact contains `pytorch_model.bin` (pickle) | safetensors-only; pickle refused by default | `AC-114` |
| T-03 | `config.json` carries `auto_map` → remote class | `trust_remote_code=False` hard-coded; fail closed | `AC-117` |
| T-04 | Plan YAML uses `!!python/object/apply:os.system` | `yaml.safe_load` only | `AC-181` |
| T-05 | Manifest with `NaN`/`Infinity`/duplicate keys/16 MB string | Strict JSON parsing with size and constant limits | `AC-183` |
| T-06 | Tensor shape claims `(10^9, 10^9)` causing OOM | Shape/dtype cross-check against file before allocation | `AC-115` |
| T-07 | Tensors modified after signing | Per-file SHA-256 verified on load | `AC-112` |
| T-08 | `--offline` ignored by a dependency | Socket guard installed at process start | `AC-175` |
| T-09 | `serve` bound to `0.0.0.0` without auth | Loopback-only default; remote mode requires an explicit token | §2.2 item 4 |
| T-10 | Logs leak home paths or tokens | Redaction layer; no absolute home paths by default | `AC-185` |
| T-11 | Temp files world-readable in `/tmp` | `workdir/.tmp` with `0700`/`0600` | `AC-187` |
| T-12 | Artifact ships a `.pth`/`.so` that executes on import | Executable-file detection → refuse to load | `AC-188` |
| T-13 | Compromised dependency | `pip-audit` in CI + pinned ranges | `AC-184` |
| T-14 | Model poisoned to produce wrong sensitivity → attacker-chosen plan | Provenance + hashes are recorded; integrity is reported but *model trust* remains the operator's responsibility | `AC-150` (documented limitation) |

**Explicit non-goal:** this tool cannot determine whether a *mathematically valid* model is *semantically trustworthy*. It guarantees artifact integrity and loader safety; it does not guarantee that weights are benign. That limitation is documented here and must appear in `README.md`.

---

## 2. MANDATORY APPSEC VERIFICATION CHECKLIST

> Every item is a release gate. `N/A` requires a written reason in this section, not silence.

### 2.1 Injection, Input Validation & Deserialization

- [ ] All external inputs (configs, plans, manifests, dataset lines, CLI args) are validated by strict schemas (`extra="forbid"`, range checks) before use. → `AC-001`, `AC-002`, `AC-111`
- [ ] YAML is parsed **only** via `yaml.safe_load`; no `yaml.load`, no `FullLoader`. A `!!python/object` payload is rejected. → `AC-181`
- [ ] JSON parsing rejects `NaN`/`Infinity`, duplicate keys, and documents larger than the configured limit. → `AC-183`
- [ ] No `pickle`, `dill`, `marshal`, `shelve`, or `torch.load(weights_only=False)` anywhere in the tree; enforced by lint (`banned-api`) **and** a CI scanner, not by convention. → `AC-114`, `AC-186`
- [ ] No `eval`, `exec`, `compile`, `__import__` on artifact-derived strings. No `subprocess` with artifact-derived arguments. → `scripts/check_forbidden_apis.py`
- [ ] Dataset text is never rendered into a shell, a template, or a log line verbatim without truncation/escaping. → review + `AC-185`

### 2.2 Access Control, Trust Boundaries & Local Exposure

- [ ] Every artifact path is resolved and asserted `is_relative_to(artifact_root)` **after** symlink resolution, before any I/O. → `AC-113`, `AC-182`
- [ ] Absolute paths, `..` segments, NUL bytes, and device paths (`/proc`, `/dev`, `\\?\`) are rejected in manifests. → `AC-182`
- [ ] `trust_remote_code` is `False` with no CLI/SDK override; models requiring it fail closed with an actionable message. → `AC-117`
- [ ] `serve` binds `127.0.0.1` by default. Binding to a non-loopback address requires both `--allow-remote` **and** a configured bearer token; missing token is a hard error at startup, not a warning. → Phase 6 review (`TASK-P6-010`)
- [ ] No privilege escalation paths: the tool never writes outside `--workdir`/`--out`, never modifies the source model, never touches `$HOME` config implicitly. → `AC-101`, `AC-107`
- [ ] *(Web analogue N/A — no user database, no sessions, no cookies, no RBAC server. IDOR analogue = path containment, covered above.)*

### 2.3 Secrets, Configuration & Operational Security

- [ ] Zero secrets, tokens or credentials in the repository or its history; `.env` ignored; no `.env.example` with real values. → `AC-185`
- [ ] No telemetry, analytics, crash reporting or update check. Verified by import-graph scan for HTTP clients. → `AC-180`
- [ ] `--offline` (default for long jobs) installs a process-wide socket guard that raises `OfflineViolationError` on any `connect`. → `AC-175`
- [ ] Logs redact absolute home paths by default and never print file contents, tokens, or full prompt text at `INFO`. → `AC-185`, `NFR-07`
- [ ] Stack traces are suppressed unless `--debug`; error messages carry a remediation hint without internal paths. → `AC-003`, `AC-172`
- [ ] Temporary files are created inside `workdir/.tmp` with `0700`/`0600` and removed on failure. → `AC-187`
- [ ] *(Web analogue N/A — no CORS, no CSP, no cookies. The analogous control is the loopback-only default and the absence of any browser surface.)*

### 2.4 File Handling, Resource Limits & Dependencies

- [ ] Artifact root is validated as a real directory (not a symlink to `/`), and unexpected executable entries (`.pth`, `.so`, `.py` shims, `__init__.py`) cause a fail-closed error. → `AC-188`
- [ ] Tensor names, shapes and dtypes are cross-checked against the manifest **before** allocation; oversized claims are rejected rather than attempted. → `AC-115`
- [ ] Decompression/parse bombs are bounded: max manifest size, max tensor header size, max tokenizer file size, max dataset line length. → `AC-183`
- [ ] Memory budgets are enforced pre-flight and at allocation time (`MemoryBudgetExceededError` before the allocation, not after the OOM). → `AC-144`, `AC-013`
- [ ] `serve` enforces request size limits, a request timeout, and a concurrency cap; no unbounded queue. → Phase 6 review
- [ ] Dependency audit (`pip-audit`) runs in CI; every accepted advisory is listed in §4 with justification and expiry. → `AC-184`
- [ ] *(SSRF analogue — N/A: the only outbound capability is Hugging Face model loading, which is disabled entirely in `--offline` mode and never used for user-supplied URLs in v1.0. No URL fetch API is exposed.)*

### 2.5 Numerical and Scientific Integrity (project-specific, release-blocking)

- [ ] No fabricated metrics: a failed run writes `status="failed"` and no numbers. → `AC-164`
- [ ] No silent fallbacks: backend/precision substitution is recorded in the result object. → `AC-071`, `AC-133`
- [ ] No false performance claims: reports state `mpo_slower_than_dense` when true. → `AC-076`
- [ ] Determinism claims are scoped to recorded hardware/versions. → `AC-151`, `SPEC §6.14`
- [ ] Sample data used for calibration cannot leak into evaluation sets; dataset hashes are recorded. → `AC-083`, `AC-150`

---

## 3. VULNERABILITY FINDINGS LOG

> Format is mandatory. Every `CRITICAL`/`HIGH` finding creates a `SEC-FIX-XXX` task in `.factory/TASKS.md` immediately.

*No findings yet — no implementation exists. The first entries will be created by `TASK-P7-003` and by `@redteam-auditor` reviews at the end of Phases 2, 4 and 6.*

### Template (do not delete)

#### [VULN-XXX] Short descriptive title
- **Severity:** `CRITICAL` | `HIGH` | `MEDIUM` | `LOW`
- **Category:** Path Traversal / Unsafe Deserialization / Resource Exhaustion / Information Disclosure / Supply Chain / Numerical Integrity
- **Location:** `src/tensorcompact/<file>.py:L<line>`
- **Status:** `OPEN` | `FIXED` | `VERIFIED`
- **Exploit Scenario (PoC):**
  Exact artifact/config + command that triggers the flaw, with observed vs expected behaviour.
- **Required Remediation:**
  Precise code/config change required to close the vector.
- **Verification Proof:**
  Command, exit code, and the regression test added (with path and assertion).

---

## 4. AUTOMATED SECURITY TOOLING LOG

| Tool / Command | Scope | Exit Code | Findings Summary |
| :--- | :--- | :--- | :--- |
| `pip-audit -r <(pip freeze)` | Dependencies | `— not run` | Deferred: no installed environment until `TASK-P1-001`. Gate owner: `TASK-P7-003` |
| `python scripts/check_forbidden_apis.py` | Source tree (`pickle`, `torch.load`, `eval`, `subprocess` on artifact data) | `— not run` | Script authored in `TASK-P6-011`; CI-wired in `TASK-P0-010` as a placeholder step |
| `bash scripts/scan_secrets.sh` | Whole repo | `— not run` | Script authored in `TASK-P6-011` |
| `ruff check --select S` (flake8-bandit) | `src/`, `tests/` | `— not run` | Rule set configured in `pyproject.toml`; enforced from `TASK-P1-001` |
| `pytest tests/security -q` | Adversarial loader/path/schema tests | `— not run` | Suite authored in Phase 4/6 |

**Accepted advisories register:** *(empty)* — each entry must include `id`, `package`, `severity`, `justification`, `expiry date`, `approver`.

---

## 5. FINAL RELEASE SIGN-OFF

- **All `CRITICAL` findings resolved & verified:** `NO` (no audit performed — nothing to audit)
- **All `HIGH` findings resolved & verified:** `NO` (same)
- **Ready for Production Delivery:** `BLOCKED`

**Blocking conditions for `APPROVED`:**

1. `TASK-P7-003` executed against a real tree with recorded command output.
2. Every §2 checkbox ticked with an `AC-` reference and an executed test.
3. `pip-audit` clean or all advisories formally accepted in §4.
4. `tests/security` green, including offline enforcement and pickle refusal.
5. `@redteam-auditor` is a **different invocation** from the implementer of the audited code (no self-review).
