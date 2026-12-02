# ADVERSARIAL SECURITY AUDIT REPORT

- **Audit Status:** `APPROVED FOR RESEARCH USE (0 CRITICAL / 0 HIGH)` — final verification at HEAD
  `1f24b06`, 2026-12-02
- **Auditor Agent:** `@redteam-auditor` (fresh subagent invocation, independent of the implementer)
- **Target Commit / Iteration:** base `bfc0497` (post-v0.1.0 delta: `TASK-P1-011`, `TASK-P3-004`,
  `TASK-P5-008`) **plus the remediation commits** up to HEAD `1f24b06`, final verification 2026-12-02.
  Locations in §3 refer to the base commit unless a remediation line is marked *(HEAD)*.
- **Scope note:** §3 records the original findings and, for each one, the executed re-verification
  against HEAD. §6 is the remediation re-audit log. The audited content is committed at `1f24b06`;
  re-run the evidence after any further change.
- **Summary Counts (after final re-audit):**
  - `CRITICAL`: 0
  - `HIGH`: 0 (VULN-004 verified closed)
  - `MEDIUM`: 7 total — **7 verified** (`VULN-001`, `VULN-002`, `VULN-005`, `VULN-006`, `VULN-007`,
    `VULN-008`, `VULN-017`), 0 open
  - `LOW`: 9 total — 3 verified (`VULN-010`, `VULN-013`, `VULN-016`), 1 partial (`VULN-012`: only the
    `q`-digest/`verify=False` residual remains), 2 accepted (`VULN-003`, `VULN-015`),
    3 open (`VULN-009`, `VULN-011`, `VULN-014`)

> **EXIT GATE RULE:** The project cannot be considered finished while any `CRITICAL` or `HIGH` finding is `OPEN`.
>
> **Independence note:** The original v0.1.0 audit was a self-audit (see `VULN-003`). The delta in §3
> (`VULN-004` … `VULN-015`) was produced by a separate `@redteam-auditor` invocation that did not write
> the audited code, so it is an independent review of that delta. The v0.1.0 corpus still needs an
> independent re-review.

---

## 1. ATTACK SURFACE & THREAT MODEL

### 1.1 System class

A local-first CLI/library. No multi-tenant server, no user database, no browser surface. The
security-relevant surface is **hostile input files** and **resource exhaustion**.

### 1.2 Assets

| Asset | CIA impact if compromised |
| :--- | :--- |
| Filesystem outside the workdir | Confidentiality + Integrity |
| Source model weights | Confidentiality (exfiltration), Integrity (poisoning) |
| Compressed artifacts | Integrity (backdoored model), Availability |
| Host CPU/GPU/RAM | Availability |
| Execution context | All three (via deserialization) |
| Experiment provenance | Integrity |

### 1.3 Trust boundaries

| Boundary | Untrusted side |
| :--- | :--- |
| B1 — artifact ingestion | model dirs, `manifest.json`, `config.json`, safetensors, tokenizers |
| B2 — configuration | plans, YAML configs, CLI args |
| B3 — datasets | calibration/evaluation corpora |
| B4 — `serve` clients | localhost HTTP callers |
| B5 — dependencies | PyPI packages |
| B6 — extensions | explicitly imported local modules only |

### 1.4 Attacker profiles

A1 malicious model publisher · A2 malicious config author · A3 malicious dataset author ·
A4 local unprivileged user · A5 LAN attacker against `serve` · A6 supply-chain attacker ·
A7 careless insider running `--online`.

### 1.5 Threat scenarios and mitigations

| ID | Scenario | Mitigation | Verified by |
| :--- | :--- | :--- | :--- |
| T-01 | Manifest points at `../../.ssh/id_rsa` | artifact-root jail after symlink resolution | `test_traversal_rejected`, `test_symlink_escape_rejected` |
| T-02 | Pickle checkpoint in the artifact | safetensors-only, explicit refusal | `test_pickle_artifact_refused` |
| T-03 | `config.json` carries `auto_map` | `trust_remote_code=False`, fail closed | `tests/security/test_artifact_security.py` |
| T-04 | YAML `!!python/object` gadget | `yaml.safe_load` only | `test_yaml_python_object_rejected` |
| T-05 | `NaN`/duplicate keys/oversized JSON | strict parser with limits | `test_json_nan_rejected`, `test_json_size_limit` |
| T-06 | Shape claims `10⁹ × 10⁹` to force OOM | geometry binding + `MAX_LAYER_ELEMENTS` before allocation (`c9f3ebe`, `VULN-004`) | `test_oversized_declared_dimensions_rejected_before_allocation` + §6 PoC |
| T-07 | Tensor modified after signing | SHA-256 on every load | `test_verify_detects_tampered_tensor` |
| T-08 | `--offline` bypassed | process-wide socket guard | `test_offline_guard_blocks_external_connections` |
| T-09 | `serve` bound publicly without auth | loopback default; remote needs token | `runtime/serving.py`, `cli.serve` |
| T-10 | Logs leak paths/tokens | redaction layer | `security/redaction.py` |
| T-11 | World-readable temp files | `workdir/.tmp` with 0700/0600 | `core/io.private_tmpdir` |
| T-12 | `.so`/`.pth` shipped in artifact | executable scan, fail closed | `test_executable_entry_refused` |
| T-13 | Compromised dependency | pinned ranges + `pip-audit` in CI | CI job `dependency-audit` |
| T-14 | Semantically poisoned but valid model | **out of scope** — documented limitation | `README §12`, this section |

### 1.6 Audited delta (post-v0.1.0)

| Change | Attacked property |
| :--- | :--- |
| `src/tensorcompact/hardware/memory_measurement.py` | private torch profiler API, `ctypes.CDLL` loading, sampler thread |
| `scripts/measure_decompose_memory.py` | `sys.path` injection, JSON on stdout, exit code |
| `serialization/manifest.py` | `kind="quantized"`, new `QuantRecord` fields, integer bounds |
| `serialization/serializer.py` | 3-tuple `collect_tensors`, quantized tensors, digests |
| `serialization/loader.py` | `_check_quantization` bypass, manifest↔tensor binding, allocation bounds |
| `cli.py` `quantize` | layer-name traversal / `add_module`, `--out` write, traceback leakage |
| `math/{numerics,svd_decomposer,tensorize}.py` | fp64 chunk accumulation, early buffer release (no new input surface) |
| `tests/{performance,integration}/**` | tamper coverage, subprocess invocation |

**Not exploitable (verified):** manifest tensor names are only dict keys; they are not used as
filesystem paths. `tensor_files` is confined by `resolve_within` before any read (`loader.py:162-163`).
No pickle/dill/marshal, no `torch.load`, no `eval`/`exec` on artifact data, no `shell=True`, no HTTP
client, no CORS headers, no browser surface.

---

## 2. MANDATORY APPSEC VERIFICATION CHECKLIST

### 2.1 Injection, Input Validation & Deserialization

- [x] External inputs validated by strict schemas (`extra="forbid"`, ranges) → `AC-001`, `AC-002`, `AC-111`
- [x] YAML parsed only via `yaml.safe_load`; `!!python/object` rejected → `test_yaml_python_object_rejected`
- [x] JSON rejects `NaN`/`Infinity`, duplicate keys, oversized documents → `tests/security/test_hardening.py`
- [x] No `pickle`/`dill`/`marshal`; `torch.load` restricted to `weights_only=True` → `scripts/check_forbidden_apis.py` (AST-based)
- [x] No `eval`/`exec`/`compile` on artifact-derived strings → AST scanner
- [x] Dataset text is never executed or interpolated into commands → review
- [x] Layer names are validated against the **instance** attribute set
      (`RESERVED_LAYER_COMPONENTS = frozenset(dir(torch.nn.Module()))`) plus the dunder ban;
      `training`, `forward`, `_modules` and `training.weight` are rejected at manifest validation with
      `ManifestSchemaError` containing "collides with nn.Module"; `quantize` exits `3` cleanly →
      `VULN-008` (verified at `1f24b06`) (`AC-110`)
- [x] Non-finite scales/zero-points are rejected by the loader → `VULN-006` (verified at `c9f3ebe`)

### 2.2 Access Control, Trust Boundaries & Local Exposure

- [x] Every artifact path resolved and asserted inside the root after symlink resolution → `AC-113`, `AC-182`
- [x] Absolute paths, `..`, NUL bytes rejected before I/O → `resolve_within`
- [x] `trust_remote_code` hard-coded `False`, no override → `AC-117`
- [x] `serve` binds `127.0.0.1`; non-loopback requires `--allow-remote` **and** a token → `cli.serve`
- [x] No writes outside `--workdir`/`--out`; source model never modified → `AC-101`, `AC-107`
- [x] No CORS headers are emitted; `serve` is a JSON-only loopback endpoint (no cookie/session surface)
- [x] `serve` validates body size, JSON shape, `input_ids`, `max_new_tokens` and the bearer token; the
      base model is loaded with `local_files_only=True` and `trust_remote_code=False` →
      `tests/integration/test_serving.py` (`AC-136`)
- [x] **serve hardening:** `Content-Type: application/json` enforced, cross-origin/DNS-rebinding
      `Origin`/`Host`/`Sec-Fetch-Site` rejected, 4096-token prompt cap, 4-way semaphore, 30 s socket
      timeout, authenticated `/health`, constant-time token comparison, `allow_remote` enforced in the
      library layer, empty `sys_version` → `VULN-017` (verified at `c9f3ebe`; residual: token optional on
      loopback, so a local unprivileged process can still call `/generate`) (`AC-136`)
- [ ] *(Residual, accepted)* local TOCTOU between the symlink scan and the later open → `VULN-015` — threat model review (`AC-113` scope)
      (`AC-113 review`)
- [x] *(IDs match `*.XF` patterns; web-specific items N/A — no DB, sessions, cookies, RBAC)*

**Excluded advisory register (patterns starting `*.XF`)** — see `.gitignore` for the rationale.

### 2.3 Secrets, Configuration & Operational Security

- [x] No secrets in the repository or history → `scripts/scan_secrets.sh` (clean, 2026-12-02)
- [x] No telemetry/analytics/update checks; no HTTP client imported anywhere → `test_no_http_clients_anywhere`
- [x] `--offline` installs a socket guard at process start → `AC-175`
- [x] Logs redact home paths and token-like strings → `security/redaction.py`
- [x] Unexpected manifest errors are typed: `RecursionError`, MPO padding validation and reserved
      layer names raise `ManifestSchemaError`; `cli.quantize` and `_swap_modules` convert `add_module`
      `KeyError`/`AttributeError` into `TensorCompactError`/`UnsupportedArchitectureError` (no Rich
      traceback) → `VULN-008`, `VULN-010`, `VULN-016` (verified at `1f24b06`) (`AC-110`)
- [x] Temp files created under `workdir/.tmp` with 0700/0600 and cleaned on failure → `core/io.AtomicDirectory`
- [x] *(CSP/HSTS/X-Frame-Options N/A — no browser surface; the only HTTP listener returns JSON)*

### 2.4 File Handling, Resource Limits & Dependencies

- [x] Artifact root validated; executable entries cause fail-closed error → `AC-188`
- [x] `in_features`/`out_features` are bound to the stored weight/quantized/MPO geometry and
      `MAX_LAYER_ELEMENTS` is enforced before module construction → `VULN-004` (verified:
      `test_oversized_declared_dimensions_rejected_before_allocation`, §6 PoC)
- [x] Tensor names/shapes/dtypes, `has_bias`, `record.tensors` and undeclared tensors are cross-checked
      before allocation → `_check_shapes` (`c9f3ebe`; `VULN-004`, `VULN-005`, `VULN-012`)
- [x] Parse bombs bounded (manifest size, JSON size, dataset line length) → `AC-183` (16 MiB cap)
- [x] Memory budget enforced pre-flight and at allocation → `AC-144`, `AC-013` (compression path; not the loader)
- [x] `group_size` has `ge=16`; the group count must equal `out * ceil(in/group_size)`, so a hostile
      `group_size` cannot amplify beyond the size of `q` on disk (no amplification found)
- [x] `serve` enforces request-size limit (64 KiB) and rejects unauthorised requests → `runtime/serving.py`
- [x] Dependency audit wired into CI (`pip-audit --strict`) → CI job `dependency-audit`
- [x] *(SSRF analogue — N/A: no URL fetch API; model loading is offline-only and local-path-based.)*

### 2.5 Numerical and Scientific Integrity

- [x] A failed benchmark writes `status="failed"` and no numbers → `test_failure_report_fabricates_nothing`
- [x] No silent fallbacks; substitution recorded in the result → `test_unavailable_backend_raises_instead_of_falling_back`
- [x] `reference_fallback` no longer bypasses the backend-availability check; an unavailable backend is
      rejected at load → `VULN-007` (verified at `c9f3ebe`)
- [x] No false performance claims; `mpo_slower_than_dense` is reported → `test_mpo_slower_flag_is_honest`
- [x] Determinism claims scoped to hardware/versions → `docs/architecture/determinism.md`
- [x] Calibration/evaluation dataset hashes recorded → `AC-083`, `AC-150`

### 2.6 Delta checklist — quantization loader (AC-134)

| # | Control | Result |
| :--- | :--- | :--- |
| 1 | `_check_quantization` runs on every load, not only with `verify=True` | **PASS** — `loader.py:176-177` is unconditional |
| 2 | bits / scheme / group_size / dtype / integer range / group count / shapes / digests / backend are cross-checked | **PASS** — `loader.py:228-342`; 7 tamper cases in `test_quantized_roundtrip.py` pass |
| 3 | Missing quantization record for a `kind="quantized"` layer is rejected | **PASS** — `loader.py:229-232`; `test_missing_quantization_record_fails_closed` |
| 4 | Record for a non-quantized layer is rejected | **PASS** — `loader.py:344-345` |
| 5 | `verify=False` cannot skip the quantization checks | **PASS** for `_check_quantization`; **PARTIAL** for content (no `q` digest) — `VULN-012` |
| 6 | Extra tensors in `tensors.safetensors` are rejected | **PASS** (`c9f3ebe`) — `test_extra_tensor_names_rejected`, §6 PoC |
| 7 | `record.tensors` is bound to the tensors actually materialised | **PASS** (`c9f3ebe`) — exact-set check + geometry binding |
| 8 | Non-finite scales / zero-points are rejected | **PASS** (`c9f3ebe`) — `test_non_finite_quantization_scales_rejected` |
| 9 | Unavailable `backend` is rejected or genuinely falls back | **PASS** (`c9f3ebe`) — rejected regardless of `reference_fallback` |
| 10 | Layer keys cannot inject module-tree attributes | **PASS** (`1f24b06`) — instance attributes and dunders rejected at manifest validation (`training`, `forward`, `_modules`, `training.weight`); `add_module` collisions are typed as a second layer (`VULN-008`) |
| 11 | `in_features`/`out_features` cannot force an arbitrary allocation | **PASS** (`c9f3ebe`) — geometry + `MAX_LAYER_ELEMENTS` |
| 12 | `verify=True` detects a modified `tensors.safetensors` | **PASS** — whole-file SHA-256 (`assert_integrity`) |
| 13 | `tensorcompact verify` fails on a manifest the loader rejects | **FAIL** — `verify` only hashes files, `VULN-014` |

### 2.7 Delta hygiene sweep

- [x] No hardcoded secrets in the new files (scanner clean; no token-like literals)
- [x] No `subprocess`/`os.system`/`shell=True` in `src/`; the two `subprocess.run` calls in
      `tests/performance/**` use a fixed `sys.executable` + constant argv and `shell=False` (audited,
      covered by the `S603` allowlist in `pyproject.toml`)
- [x] No HTTP client / no CORS / no `eval` / no `pickle`
- [x] `psutil` is a declared core dependency (`pyproject.toml:45`)
- [x] `serve` loads the base model with `local_files_only=True`, `trust_remote_code=False`, and no
      request field maps to a path → `tests/integration/test_serving.py` (`AC-136`)
- [ ] `ctypes.CDLL("libc.so.6")` loads a library by bare soname → `VULN-009` (`review`, measurement
      harness only)
- [x] `serve` hardening: `Content-Type`, `Origin`/`Host`/`Sec-Fetch-Site`, prompt cap, semaphore,
      socket timeout, authenticated `/health`, constant-time token, library-level `allow_remote`,
      empty `sys_version` → `VULN-017` (verified at `c9f3ebe`; residual: token optional on loopback)
      (`AC-136`)

---

## 3. VULNERABILITY FINDINGS LOG

### [VULN-001] Shape optimiser selected unrepresentable factorisations
- **Severity:** `MEDIUM`
- **Category:** Scientific integrity / silent quality loss
- **Location:** `src/tensorcompact/math/shape_optimizer.py`
- **Status:** `VERIFIED`
- **Exploit Scenario:** A factorisation such as `(2, 2048)` for the output dimension has a first cut of
  `p₁ = 4096` but a *rank capacity* of 2. The cost model saw few parameters and ranked it first, so the
  produced MPO could never exceed bond rank 2 — silently capping quality far below the requested rank.
- **Required Remediation:** Add an achievable-rank capacity filter and reject candidates that cannot hold
  `min(max_rank, best_possible)`.
- **Verification Proof:** `tests/numerical/test_shape_optimizer.py`; rejection reason
  `E0301_RANK_CAPACITY`; capacity added to the cost model.

### [VULN-002] `trust_remote_code` scanner produced false positives
- **Severity:** `MEDIUM`
- **Category:** Tooling correctness (security gate that cries wolf gets disabled)
- **Location:** `scripts/check_forbidden_apis.py`
- **Status:** `VERIFIED`
- **Exploit Scenario:** A regex flagged the strings `"trust_remote_code=True is never supported"` inside
  error messages, so the gate failed on code that *enforces* the policy. Repeated false positives train
  maintainers to bypass the check.
- **Required Remediation:** Parse the AST and flag only real keyword arguments with a `True` constant.
- **Verification Proof:** `python scripts/check_forbidden_apis.py` → `OK: scanned 131 Python files`;
  the adapter's guards still exist and are tested.

### [VULN-003] Auditor independence not satisfied
- **Severity:** `LOW` (process)
- **Category:** Governance
- **Location:** `.factory/AGENTS.md §3`
- **Status:** `OPEN` (accepted, documented; **partially mitigated** — the 2026-12-02 delta in this
  section was produced by a fresh invocation independent of the implementer)
- **Exploit Scenario:** A defect introduced and overlooked by the same agent passes the audit.
- **Required Remediation:** Run `TASK-P7-003` again from a fresh session or a human reviewer for the
  original v0.1.0 corpus.
- **Verification Proof:** recorded here and in `reports/FINAL_REPORT.md §5`.

### [VULN-004] Manifest layer dimensions are trusted metadata → unbounded allocation (artifact decompression bomb)
- **Severity:** `HIGH`
- **Category:** Uncontrolled resource consumption / allocation from untrusted metadata
  (CWE-409, CWE-789)
- **Location:** `src/tensorcompact/serialization/loader.py:191-213` (`_check_shapes`),
  `src/tensorcompact/serialization/loader.py:52-62` (dense `materialise`),
  `src/tensorcompact/cli.py:350-363` (`quantize` materialises every layer)
- **Status:** `VERIFIED (fixed in c9f3ebe, 2026-12-02)`
- **Remediation re-verification:** geometry binding + `MAX_LAYER_ELEMENTS` reject the PoC at
  `load_compressed_model` with `ManifestSchemaError` and no allocation; via the CLI it renders
  `[FAIL] ManifestSchemaError` and exits `3` with no traceback. A legitimate dense artifact and a
  legitimate quantized artifact still load and materialise. Regression test
  `test_oversized_declared_dimensions_rejected_before_allocation` passes.
- **Exploit Scenario:** `_check_shapes` compares `manifest.tensor_shapes` against the stored tensors, but
  **never** compares `LayerRecord.in_features`/`out_features` against the weight shape. A manifest can
  therefore declare a `dense` layer of `60 000 × 60 000` (14.4 GB) while shipping a 16×16 weight; the
  artifact loads cleanly and `materialise()` calls `torch.nn.Linear(60_000, 60_000)` before any shape
  check can object. `torch.nn.Linear` allocates first and broadcasts the copy afterwards, so the data
  does not need to be present in the file. Values such as `2e9 × 2e9` overflow the storage calculation
  (16 EB). The new `quantize` command materialises **every** layer, making this a single-command DoS on
  a hostile artifact; `serve`/library consumers are equally affected.
- **PoC (reproduced on `bfc0497`):**
  ```bash
  # build a normal artifact, then only edit the manifest dimensions
  python - <<'PY'
  import json, tempfile, torch
  from pathlib import Path
  from tensorcompact.serialization.serializer import save_compressed_model
  from tensorcompact.serialization.loader import load_compressed_model
  tmp = Path(tempfile.mkdtemp())
  art = tmp / "oom"
  save_compressed_model(torch.nn.Sequential(torch.nn.Linear(16, 16)), art,
                        model_architecture="synthetic")
  raw = json.loads((art / "manifest.json").read_text())
  raw["layers"]["0"]["in_features"] = raw["layers"]["0"]["out_features"] = 60_000
  (art / "manifest.json").write_text(json.dumps(raw))
  loaded = load_compressed_model(art)          # ACCEPTED
  print(loaded.manifest.layers["0"].in_features)  # 60000
  loaded.materialise("0")                      # tries to allocate 14.4 GB
  PY
  ```
  Observed: `load_compressed_model` succeeds; under a 4 GiB `RLIMIT_AS`, `materialise` raises
  `DefaultCPUAllocator: can't allocate memory: you tried to allocate 10000000000 bytes`.
  With `2_000_000_000` the allocator reports `Storage size calculation overflowed with sizes=[2000000000, 2000000000]`.
- **Required Remediation:** In `_check_shapes`, validate the *declared layer geometry* against the stored
  tensors, not only `tensor_shapes`:
  dense → weight shape `== (out_features, in_features)`; quantized → `q == (out*ceil(in/group), group)`,
  `scales/zeros` layout; MPO → the padding factors multiply to the padded dims and match the core
  shapes. Enforce a hard `MAX_LAYER_ELEMENTS` (or the `AC-144` memory budget) **before**
  `torch.nn.Linear`/module construction, and never trust `in_features`/`out_features` as standalone
  metadata.
- **Verification Proof:** a regression test that loads the manifest above and expects
  `ManifestSchemaError` at `load_compressed_model` (before `materialise`); re-run
  `python -m pytest tests/security tests/integration/test_quantized_roundtrip.py -q`.

### [VULN-005] `has_bias` is not cross-checked → silently random bias
- **Severity:** `MEDIUM`
- **Category:** Integrity / fail-open (CWE-1288)
- **Location:** `src/tensorcompact/serialization/loader.py:56-62` (dense),
  `src/tensorcompact/serialization/loader.py:96-100` (MPO),
  `src/tensorcompact/serialization/loader.py:72-87` (quantized),
  `src/tensorcompact/serialization/manifest.py:34`
- **Status:** `VERIFIED (fixed in c9f3ebe, 2026-12-02)`
- **Remediation re-verification:** both directions (declared bias without tensor, stored bias with
  `has_bias=false`) are rejected by `_geometry_problems`/the exact-set check; a legitimate bias-bearing
  dense layer still materialises with the expected bias. Regression test `test_has_bias_mismatch_rejected`.
- **Exploit Scenario:** A manifest declares `has_bias: true` but ships no `<layer>.bias` tensor.
  `materialise` builds `torch.nn.Linear(..., bias=True)` and only copies the bias when the tensor exists,
  so the module keeps the **randomly initialised** bias. The artifact loads, inference runs, and the
  output is silently wrong — the loader is supposed to fail closed on a structurally invalid artifact.
  The reverse (`has_bias: false` with a bias tensor present) silently drops data.
- **PoC (reproduced on `bfc0497`):**
  ```bash
  # take a bias-free model, then set has_bias=true in the manifest (no bias tensor added)
  python - <<'PY'
  import json, tempfile, torch
  from pathlib import Path
  from tensorcompact.serialization.serializer import save_compressed_model
  from tensorcompact.serialization.loader import load_compressed_model
  tmp = Path(tempfile.mkdtemp()); art = tmp / "b"
  save_compressed_model(torch.nn.Sequential(torch.nn.Linear(16, 16, bias=False)), art,
                        model_architecture="synthetic")
  raw = json.loads((art / "manifest.json").read_text())
  raw["layers"]["0"]["has_bias"] = True
  (art / "manifest.json").write_text(json.dumps(raw))
  m = load_compressed_model(art).materialise("0")
  print(m.bias is None, m.bias[:3])   # False, tensor([-0.0211, -0.0518, ...])
  PY
  ```
- **Required Remediation:** In `_check_shapes`, assert `record.has_bias == (f"{name}.bias" in tensors)`
  for every layer and fail closed otherwise; do not fall back to a randomly initialised parameter.
- **Verification Proof:** a test that mutates `has_bias` in both directions and expects
  `ManifestSchemaError`.

### [VULN-006] Non-finite scales / zero-points are accepted → silent NaN inference
- **Severity:** `MEDIUM`
- **Category:** Numerical integrity / fail-open
- **Location:** `src/tensorcompact/serialization/loader.py:323-342` (digests are only
  self-consistency anchors), `src/tensorcompact/serialization/loader.py:295-318` (only `q` is
  range-checked), `src/tensorcompact/quantizer/group_quantization.py:76-95`
- **Status:** `VERIFIED (fixed in c9f3ebe, 2026-12-02)`
- **Remediation re-verification:** `_check_quantization` now rejects non-finite `scales`/`zeros` even
  when both digests are recomputed; the PoC raises `ManifestSchemaError`. Regression test
  `test_non_finite_quantization_scales_rejected`; a legitimate quantized artifact still loads and
  produces a finite weight.
- **Exploit Scenario:** The loader verifies that `scales_sha256`/`zero_points_sha256` match the stored
  buffers, but never checks that those buffers are finite. A corrupt (or hand-built) artifact with
  `scales = NaN` and the digest recomputed passes every check; `dense_weight()` then returns an
  all-NaN matrix and inference silently produces NaN. The quantiser itself rejects NaN for the affine
  path (`group_quantization.py:55`) but not for the symmetric path (`:76-95`).
- **PoC (reproduced on `bfc0497`):**
  ```bash
  python - <<'PY'
  import json, tempfile, torch
  from pathlib import Path
  from safetensors.torch import load_file, save_file
  from tensorcompact.core.config import QuantPolicy
  from tensorcompact.core.provenance import sha256_bytes, sha256_tensor
  from tensorcompact.quantizer.hybrid_quant import apply_policy
  from tensorcompact.serialization.loader import load_compressed_model
  from tensorcompact.serialization.serializer import save_compressed_model

  m = torch.nn.Sequential(torch.nn.Linear(16, 16))
  apply_policy(m, QuantPolicy(dense_default="int8", group_size=16))
  art = Path(tempfile.mkdtemp()) / "q"
  save_compressed_model(m, art, model_architecture="synthetic")

  t = {k: v.clone() for k, v in load_file(str(art / "tensors.safetensors")).items()}
  t["0.scales"][:] = float("nan")
  save_file(t, str(art / "tensors.safetensors"))
  raw = json.loads((art / "manifest.json").read_text())
  raw["tensor_files"]["tensors.safetensors"]["sha256"] = sha256_bytes(
      (art / "tensors.safetensors").read_bytes()
  )
  raw["tensor_files"]["tensors.safetensors"]["bytes"] = (art / "tensors.safetensors").stat().st_size
  raw["quantization"]["0"]["scales_sha256"] = sha256_tensor(t["0.scales"])
  (art / "manifest.json").write_text(json.dumps(raw))

  loaded = load_compressed_model(art)               # ACCEPTED
  w = loaded.materialise("0").dense_weight()
  print("finite:", bool(torch.isfinite(w).all()))   # False
  PY
  ```
- **Required Remediation:** in `_check_quantization`, add
  `if not torch.isfinite(scales).all(): problem...` and the same for `zeros`; add
  `torch.isfinite(weight).all()` to `quantize_symmetric` for parity with `quantize_affine`.
- **Verification Proof:** tamper test with NaN scales must raise `ManifestSchemaError`; the symmetric
  quantiser must raise `NumericalError` on a NaN input.

### [VULN-007] `reference_fallback` default defeats the backend-availability check and no fallback occurs
- **Severity:** `MEDIUM`
- **Category:** Fail-open / incorrect fallback semantics (violates the “no silent substitution” rule)
- **Location:** `src/tensorcompact/serialization/loader.py:331-342`,
  `src/tensorcompact/serialization/manifest.py:94-97` (`reference_fallback: bool = True`),
  `src/tensorcompact/quantizer/hybrid_quant.py:41,52-60`
- **Status:** `VERIFIED (fixed in c9f3ebe, 2026-12-02)`
- **Remediation re-verification:** the loader now rejects any unavailable backend regardless of
  `reference_fallback` (`backend="bitsandbytes"` PoC → `ManifestSchemaError` at load); a legitimate
  `torch_reference` artifact still loads and dequantizes.
- **Exploit Scenario:** `_check_quantization` only rejects an unavailable backend when
  `reference_fallback` is `False` — but `True` is the **schema default**, so a manifest that simply
  omits the field passes. The loader then builds `QuantizedLinear(backend_name="bitsandbytes")`
  (unavailable), while the module hard-codes `reference_fallback = True`. `load_compressed_model`
  succeeds; the first `dense_weight()` raises `NotImplementedError`. The artifact is accepted with a
  capability claim it cannot honour, and the recorded fallback is a lie.
- **PoC (reproduced on `bfc0497`):**
  ```bash
  python - <<'PY'
  import json, tempfile, torch
  from pathlib import Path
  from tensorcompact.core.config import QuantPolicy
  from tensorcompact.quantizer.hybrid_quant import apply_policy
  from tensorcompact.serialization.loader import load_compressed_model
  from tensorcompact.serialization.serializer import save_compressed_model

  m = torch.nn.Sequential(torch.nn.Linear(16, 16))
  apply_policy(m, QuantPolicy(dense_default="int8", group_size=16))
  art = Path(tempfile.mkdtemp()) / "q"
  save_compressed_model(m, art, model_architecture="synthetic")
  raw = json.loads((art / "manifest.json").read_text())
  raw["quantization"]["0"]["backend"] = "bitsandbytes"  # unavailable; reference_fallback defaults True
  (art / "manifest.json").write_text(json.dumps(raw))

  loaded = load_compressed_model(art)              # ACCEPTED
  loaded.materialise("0").dense_weight()           # NotImplementedError
  PY
  ```
  Observed: `LOAD PASSED`; `materialise("0").dense_weight()` →
  `NotImplementedError` (empty message).
- **Required Remediation:** resolve the backend at load time. Reject an unavailable backend regardless
  of the flag, or genuinely substitute `torch_reference`, set `backend_name="torch_reference"` on the
  reconstructed module and record the substitution in the manifest/result. Change the
  `reference_fallback` default to `False` so omission fails closed.
- **Verification Proof:** `test_unavailable_backend_raises_instead_of_falling_back` extended to the
  loader path.

### [VULN-008] Untrusted layer names reach `getattr`/`add_module` → uncaught exception + full traceback
- **Severity:** `MEDIUM`
- **Category:** Input validation / denial of service / stack-trace disclosure (CWE-248, CWE-209)
- **Location:** `src/tensorcompact/cli.py:353-363`, `src/tensorcompact/serialization/manifest.py:130`
  (`layers: dict[str, LayerRecord]` has no key validator), `src/tensorcompact/serialization/loader.py:139-188`
- **Status:** `VERIFIED (fixed at 1f24b06, 2026-12-02)`
- **Remediation re-verification (1f24b06):** `RESERVED_LAYER_COMPONENTS = frozenset(dir(torch.nn.Module()))`
  now uses the **instance** set, so `training`, `forward`, `_modules` (`_parameters`, `_buffers`) and
  `training.weight` are rejected at `Manifest.model_validate` with a `ManifestSchemaError` containing
  "collides with nn.Module". PoC rebuilt per name with coherent `record.tensors`, `tensor_shapes`,
  `precision_policy`, `padding_metadata` and `rank_configuration`: all four are rejected at load; the
  CLI renders `[FAIL] ManifestSchemaError` and exits `3` with no traceback; a legitimate numeric layer
  `"0"` still loads. The regression test now renames the tensors/shapes/padding/rank and asserts the
  message, so it no longer passes via the secondary `E0703` tensor check.
- **Exploit Scenario:** `manifest.layers` keys are attacker-controlled and are split on `.` and fed to
  `getattr(node, part, None)` and `node.add_module(part, ...)`. A key that collides with a `Module`
  attribute raises `KeyError`; a dotted key whose prefix is a non-`Module` attribute (e.g.
  `training.weight`) returns a non-module from `getattr` and raises `AttributeError`. Neither is a
  `TensorCompactError`, so `_guard` does not catch it: the real CLI prints a full Rich traceback panel
  (source lines, absolute paths, torch version) and exits 1 even without `--debug`. The same hostile
  manifest also crashes `quantize`, so no artifact is produced. `add_module` does block dunder and
  existing-attribute names, so **no attribute overwrite or code execution was achieved**.
- **PoC (reproduced on `bfc0497`):**
  ```bash
  python - <<'PY'
  import json, torch
  from pathlib import Path
  from safetensors.torch import load_file, save_file
  from tensorcompact.core.provenance import sha256_bytes
  from tensorcompact.serialization.serializer import save_compressed_model

  art = Path("/tmp/opencode/audit-poc-inj")
  save_compressed_model(torch.nn.Sequential(torch.nn.Linear(8, 8, bias=False)), art,
                        model_architecture="synthetic")
  t = {k: v.clone() for k, v in load_file(str(art / "tensors.safetensors")).items()}
  t["training.weight"] = t.pop("0.weight")          # "training" is a torch.nn.Module attribute
  save_file(t, str(art / "tensors.safetensors"))
  raw = json.loads((art / "manifest.json").read_text())
  raw["layers"]["training"] = raw["layers"].pop("0")
  raw["layers"]["training"]["tensors"] = ["training.weight"]
  raw["tensor_shapes"]["training.weight"] = raw["tensor_shapes"].pop("0.weight")
  raw["tensor_files"]["tensors.safetensors"]["sha256"] = sha256_bytes(
      (art / "tensors.safetensors").read_bytes()
  )
  raw["tensor_files"]["tensors.safetensors"]["bytes"] = (art / "tensors.safetensors").stat().st_size
  (art / "manifest.json").write_text(json.dumps(raw))
  PY
  tensorcompact quantize --model /tmp/opencode/audit-poc-inj --out /tmp/opencode/out
  # → KeyError: "attribute 'training' already exists" + full traceback panel, exit 1
  ```
  A layer key `training.weight` raises `AttributeError: 'bool' object has no attribute 'add_module'`.
- **Required Remediation:** validate layer keys and every dotted component with an identifier regex
  (`^[A-Za-z_][A-Za-z0-9_]*$`), reject reserved/dunder names and prefix collisions (a leaf that is also
  an interior node), and wrap the tree reconstruction in a `ManifestSchemaError`. In parallel, broaden
  `_guard` to map unexpected exceptions to a sanitized error unless `--debug` is set.
- **Verification Proof:** tests with keys `training`, `training.weight`, `__class__`, `a..b`; the CLI
  must exit non-zero with a one-line error and no traceback.

### [VULN-009] Dynamic loader resolves `libc.so.6` by bare soname
- **Severity:** `LOW`
- **Category:** Insecure library loading (CWE-427)
- **Location:** `src/tensorcompact/hardware/memory_measurement.py:44`
- **Status:** `OPEN` (measurement harness only; not reachable from an artifact; unchanged in the
  working-tree remediation)
- **Exploit Scenario:** `ctypes.CDLL("libc.so.6")` resolves through the dynamic loader search path.
  A local attacker who controls `LD_LIBRARY_PATH`/`LD_PRELOAD` for the measurement process can get a
  rogue object loaded and its `malloc_trim` invoked. The call is best-effort, so the only observable
  effect is arbitrary native code execution in the harness process — still code execution.
- **Required Remediation:** use `ctypes.CDLL(None)` (the already-loaded program handle exposes
  `malloc_trim` on glibc) or `ctypes.util.find_library("c")` with an absolute path; declare
  `argtypes = [ctypes.c_int]`, `restype = ctypes.c_int`.
- **Verification Proof:** `release_free_memory()` remains a no-op when the symbol is absent; no new
  import; unit test monkeypatches `CDLL` to assert the handle argument.

### [VULN-010] Deeply nested JSON raises `RecursionError` past the manifest error boundary
- **Severity:** `LOW`
- **Category:** Parser robustness / traceback disclosure
- **Location:** `src/tensorcompact/core/io.py:73-100`, `src/tensorcompact/serialization/loader.py:121-124`
- **Status:** `VERIFIED (fixed in c9f3ebe, 2026-12-02)`
- **Remediation re-verification:** `read_json_strict` now maps `RecursionError` to `ValueError`, and
  `_read_manifest` maps that to `ManifestSchemaError`. The 200 000-deep JSON PoC is rejected with
  `[E0703] manifest.json is malformed: … JSON nesting exceeds the parser depth limit`. Regression test
  `test_deeply_nested_json_rejected`.
- **Exploit Scenario:** `read_json_strict` does not bound nesting depth. A ≤16 MiB `manifest.json` with
  ~200 000 nested arrays makes `json.loads` raise `RecursionError`; `_read_manifest` catches only
  `ValueError`, so the exception escapes `_guard` and the CLI prints a traceback. The process exits;
  no partial load occurs.
- **PoC (reproduced on `bfc0497`):**
  ```bash
  python - <<'PY'
  from pathlib import Path
  from tensorcompact.serialization.loader import load_compressed_model
  p = Path("/tmp/opencode/audit-poc-deep"); p.mkdir(parents=True, exist_ok=True)
  (p/"manifest.json").write_text(
      '{"format":"tensorcompact-mpo","format_version":"1.0","model_architecture":"x",'
      '"metadata":' + '['*200000 + ']'*200000 + '}')
  load_compressed_model(p)   # RecursionError
  PY
  ```
- **Required Remediation:** catch `RecursionError` in `_read_manifest` and map it to
  `ManifestSchemaError`; optionally cap nesting depth in `read_json_strict`.
- **Verification Proof:** the snippet above must raise `ManifestSchemaError` with no traceback.

### [VULN-011] Private torch profiler API fallback is incomplete
- **Severity:** `LOW`
- **Category:** Availability / private-API drift
- **Location:** `src/tensorcompact/hardware/memory_measurement.py:125-159`
- **Status:** `OPEN` (unchanged in the working-tree remediation; re-verified 2026-12-02)
- **Exploit Scenario:** Only `ImportError` on the private import is handled. The `profile(...)` context
  itself is not wrapped, and `MemoryProfile(...)`/`_peak_from_timeline(...)` are caught only for
  `(AttributeError, RuntimeError, TypeError, ValueError)`. A future torch rename that raises
  `KeyError`/`IndexError` (or a profiler build that raises on context entry) escapes instead of
  returning `available=False`. A partial timeline that still parses would be reported as
  `available=True` with an under-reported peak; there is no cross-check against the RSS instrument.
- **PoC (reproduced on `bfc0497`, torch 2.15.0):** monkeypatch
  `torch.profiler._memory_profiler.MemoryProfile` to raise `KeyError` → the exception escapes
  `measure_tensor_peak` (`UNCAUGHT ... KeyError 'v2: kineto_results renamed'`).
- **Required Remediation:** wrap the `profile` context and the timeline folding in the same
  `available=False` boundary; catch `KeyError`/`IndexError`; treat an empty/partial timeline
  (`allocations == 0` while the callable allocated) as unavailable.
- **Verification Proof:** a test that injects a failing `MemoryProfile` and asserts
  `TensorMemorySample.available is False` and `reason` is populated.

### [VULN-012] Manifest↔tensor binding is not enforced (extra tensors, lying `record.tensors`, `verify=False`)
- **Severity:** `LOW`
- **Category:** Integrity metadata validation
- **Location:** `src/tensorcompact/serialization/loader.py:191-213`, `:233-237`, `:165-174`
- **Status:** `PARTIAL (c9f3ebe)` — extra tensors and `record.tensors` fixed; residual `q`
  digest/`verify=False` gap
- **Remediation re-verification:** an extra `evil.extra` tensor and a `record.tensors` list pointing at
  another layer's tensor are both rejected with `ManifestSchemaError`; a legitimate artifact still
  loads. Regression test `test_extra_tensor_names_rejected`. `QuantRecord` still has no `q_sha256`, so
  `load_compressed_model(..., verify=False)` remains unanchored for `q` content — documented, not used
  by the CLI or `serve` (both default to `verify=True`).
- **Exploit Scenario:**
  1. Undeclared tensors are accepted: add `evil.extra` to `tensors.safetensors` (and update the file
     digest) → the loader keeps it in `LoadedModel.tensors` and `stats().params` includes it. This is
     data smuggling / schema drift, not a parser escape.
  2. `record.tensors` is only used for `_check_shapes`; `materialise` derives keys from the layer name
     (`f"{name}.weight"`). A manifest can point `record.tensors` at another layer's tensor and have the
     shape check validate the wrong object.
  3. `q` has no per-tensor digest (only `scales`/`zeros` do). With `verify=False` the whole-file digest
     is skipped and nothing binds the `q` content; a modified in-range `q` is accepted (reproduced:
     `verify=True/False: tampered q ACCEPTED` after recomputing the file digest).
- **PoC (extra tensor, reproduced on `bfc0497`):**
  ```bash
  python - <<'PY'
  import json, tempfile, torch
  from pathlib import Path
  from safetensors.torch import load_file, save_file
  from tensorcompact.core.provenance import sha256_bytes
  from tensorcompact.serialization.loader import load_compressed_model
  from tensorcompact.serialization.serializer import save_compressed_model

  art = Path(tempfile.mkdtemp()) / "x"
  save_compressed_model(torch.nn.Sequential(torch.nn.Linear(8, 8)), art,
                        model_architecture="synthetic")
  t = {k: v.clone() for k, v in load_file(str(art / "tensors.safetensors")).items()}
  t["evil.extra"] = torch.arange(1024, dtype=torch.float32)
  save_file(t, str(art / "tensors.safetensors"))
  raw = json.loads((art / "manifest.json").read_text())
  raw["tensor_files"]["tensors.safetensors"]["sha256"] = sha256_bytes(
      (art / "tensors.safetensors").read_bytes()
  )
  raw["tensor_files"]["tensors.safetensors"]["bytes"] = (art / "tensors.safetensors").stat().st_size
  (art / "manifest.json").write_text(json.dumps(raw))
  loaded = load_compressed_model(art)        # ACCEPTED
  print("evil.extra" in loaded.tensors)       # True
  print(loaded.stats()["params"])             # includes the 1024 undeclared values
  PY
  ```
- **Required Remediation:** reject tensors that are not in the union of declared layer tensors; assert
  `record.tensors == expected_names(layer, kind)`; add `q_sha256` to `QuantRecord`, or document
  `verify=False` as unsuitable for untrusted artifacts.
- **Verification Proof:** an artifact with an extra tensor and a `record.tensors` mismatch must raise
  `ManifestSchemaError`.

### [VULN-013] `quantize_symmetric` lacks the non-finite guard present in `quantize_affine`
- **Severity:** `LOW`
- **Category:** Numerical consistency
- **Location:** `src/tensorcompact/quantizer/group_quantization.py:76-95` (compare `:55`)
- **Status:** `VERIFIED (fixed in c9f3ebe, 2026-12-02)`
- **Remediation re-verification:** `quantize_symmetric` now raises `NumericalError` on a NaN input;
  regression test `test_symmetric_quantization_rejects_non_finite` passes.
- **Exploit Scenario:** `quantize_affine` rejects `NaN`/`Inf` inputs, but `quantize_symmetric` did not;
  a NaN weight produces all-NaN `scales` that are then persisted and accepted by the loader (see
  `VULN-006`). The two schemes currently disagree on the input contract.
- **Required Remediation:** add `if not torch.isfinite(weight).all(): raise NumericalError(...)` before
  `_groups`.
- **Verification Proof:** unit test in `tests/numerical/` for both schemes.

### [VULN-014] `tensorcompact verify` passes artifacts that the loader rejects
- **Severity:** `LOW`
- **Category:** Verification semantics / operator deception
- **Location:** `src/tensorcompact/serialization/loader.py:355-368`,
  `src/tensorcompact/cli.py:471-483`
- **Status:** `OPEN` (unchanged in the working-tree remediation; re-verified 2026-12-02: `bits=7` →
  `load` rejects, `verify_model_integrity` still returns `verified=True`)
- **Exploit Scenario:** `verify_model_integrity` only hashes declared files; it never runs
  `Manifest.model_validate` results through `_check_shapes`/`_check_quantization`. A quantized artifact
  with `bits=7` is refused by `load_compressed_model` (`ManifestSchemaError`) but
  `verify_model_integrity` reports `verified=True, files_checked=1`, so an operator or CI gate that
  relies on `verify` ships an artifact `serve`/`quantize` will refuse.
- **PoC (reproduced on `bfc0497`):**
  ```bash
  python - <<'PY'
  import json, tempfile, torch
  from pathlib import Path
  from tensorcompact.core.config import QuantPolicy
  from tensorcompact.quantizer.hybrid_quant import apply_policy
  from tensorcompact.serialization.loader import load_compressed_model, verify_model_integrity
  from tensorcompact.serialization.serializer import save_compressed_model

  m = torch.nn.Sequential(torch.nn.Linear(16, 16))
  apply_policy(m, QuantPolicy(dense_default="int8", group_size=16))
  art = Path(tempfile.mkdtemp()) / "q"
  save_compressed_model(m, art, model_architecture="synthetic")
  raw = json.loads((art / "manifest.json").read_text())
  raw["quantization"]["0"]["bits"] = 7          # loader rejects this
  (art / "manifest.json").write_text(json.dumps(raw))

  try:
      load_compressed_model(art)
  except Exception as exc:
      print("load:", type(exc).__name__)         # ManifestSchemaError
  print("verify:", verify_model_integrity(art).verified)   # True
  PY
  ```
- **Required Remediation:** run the schema, `_check_shapes` and `_check_quantization` checks in
  `verify_model_integrity` (without materialising) and report a distinct failure status.
- **Verification Proof:** the PoC above must print `verified=False`; CLI exit code non-zero.

### [VULN-015] TOCTOU between the artifact scan and later opens
- **Severity:** `LOW` (accepted residual risk)
- **Category:** Path handling / race (CWE-367)
- **Location:** `src/tensorcompact/serialization/loader.py:149-174`,
  `src/tensorcompact/serialization/integrity.py:33-38`
- **Status:** `OPEN` (accepted; requires local write access to the artifact directory, pre-existing)
- **Exploit Scenario:** `scan_artifact_root` rejects symlinks and `resolve_within` validates declared
  names, but the later `load_file(root/"tensors.safetensors")`, `read_json_strict(root/"config.json")`
  and `verify_files`' `root/name` re-open by joined name. A local attacker who can write to the artifact
  directory can swap a regular file for a symlink between the scan and the open. Artifact content alone
  cannot trigger it; the read is then parsed by safetensors/JSON, not executed.
- **Required Remediation:** open resolved targets once with `O_NOFOLLOW` and feed the descriptor (or an
  `os.fstat` inode comparison) to the parser; re-scan immediately before the first open.
- **Verification Proof:** a race harness with `LD_PRELOAD`/`inotify` is out of scope for this release;
  documented as an accepted local-attacker risk.

### [VULN-016] MPO padding factors are not length/range-validated → raw `ValueError` from `zip(strict=True)`
- **Severity:** `LOW`
- **Category:** Input validation / traceback disclosure (fail-closed with the wrong exception type)
- **Location:** `src/tensorcompact/serialization/loader.py:278-285` (`_geometry_problems`),
  `src/tensorcompact/serialization/manifest.py:50-92` (`PaddingRecord`)
- **Status:** `VERIFIED (fixed at c9f3ebe, 2026-12-02)`
- **Exploit Scenario:** on the intermediate tree, `PaddingRecord` accepted `in_factors`/`out_factors`
  of different lengths, factors `< 1`, and `padded_*` values that are not the product of the factors.
  `_geometry_problems` then called `zip(..., strict=True)` and raised a raw `ValueError` inside
  `_check_shapes`; the CLI printed the full Rich traceback.
- **Remediation re-verification:** `PaddingRecord._consistent_factors` now enforces equal lengths,
  every factor `>= 1`, and `padded_out/in == prod(factors)`. The PoC
  (`in_factors.append(1)` on the compressed artifact) now renders `[FAIL] ManifestSchemaError` and
  exits `3` with no traceback; the load-time `zip` path is unreachable for a length mismatch.
- **Required Remediation (recorded for history):** keep the `PaddingRecord` model validator; wrapping
  `_geometry_problems` defensively remains good practice.
- **Verification Proof:** all three mutations (length mismatch, `0` factor, `padded_out` mismatch) on
  a compressed artifact raise `ManifestSchemaError` at `load_compressed_model`; the CLI renders
  `[FAIL] ManifestSchemaError` and exits `3`, no traceback. Re-verified at HEAD `c9f3ebe`.

### [VULN-017] `serve` endpoint lacks browser/DoS hardening (blind CSRF, unauthenticated `/health`)
- **Severity:** `MEDIUM`
- **Category:** Local service exposure / resource exhaustion (CWE-352, CWE-770, CWE-306)
- **Location:** `src/tensorcompact/runtime/serving.py:38-260` (HEAD `c9f3ebe`),
  `src/tensorcompact/cli.py` `serve`
- **Status:** `VERIFIED (fixed at c9f3ebe, 2026-12-02; local-only residual documented)`
- **Remediation re-verification:** the endpoint now requires `Content-Type: application/json` (with an
  optional `; charset=` parameter), rejects non-loopback `Origin`/`Host` and
  `Sec-Fetch-Site: cross-site` (403), caps prompts at 4096 tokens, rejects booleans in `input_ids`,
  gates generation with a 4-way `BoundedSemaphore` (5th concurrent request → 429), sets a 30 s socket
  timeout, authenticates `/health`, compares the bearer token with `hmac.compare_digest`, enforces
  `allow_remote` in `serving.serve` as well as the CLI, and blanks `sys_version`. Measured: health
  without token 401; `text/plain` 415; evil `Origin`/`Host`/`Sec-Fetch-Site` 403; 5000 ids 422;
  `[true,2]` 422; legitimate generation 200; 6 concurrent requests → 4×200 + 2×429; `500` detail is
  only the exception class. Residual: the bearer token is still optional on loopback (a local
  unprivileged process can call `/generate`), `/health` does not apply the Origin/Host check (it is
  authenticated and returns only `{"status":"ok"}`), and `ThreadingHTTPServer` remains
  thread-per-connection (bounded by the 30 s timeout, not by a connection cap).
- **Original exploit scenario (pre-fix):** the endpoint performed real greedy generation. It accepted
  any `Content-Type`, did not check `Origin`, `Sec-Fetch-Site` or `Host`, and did not require a token
  on loopback (the default was `None`).
  A malicious web page can therefore send a "simple" cross-origin `POST` to
  `http://127.0.0.1:8765/generate` and trigger up to 512 decoding steps per request; DNS rebinding
  (no `Host` check) can turn that into same-origin access to the responses. `ThreadingHTTPServer`
  spawns an unbounded thread per connection with no socket timeout or rate limit, and `input_ids`
  length is bounded only by the 64 KiB body, so a local process or a drive-by page can exhaust
  CPU/RAM/file descriptors. `/health` is unauthenticated even when `--token` is set and returns
  `model_id`; the token is compared with `==` (not constant-time).
  **Not exploitable:** no request field reaches the filesystem; the base model path is fixed at
  startup and loaded with `local_files_only=True` / `trust_remote_code=False`; `500` responses expose
  only the exception class name (verified with a fake generator raising `OSError("/etc/passwd…")`).
  Minor: a client that disconnects before the response triggers `socketserver`'s default
  `handle_error`, which prints a traceback with local source paths to **stderr** (not to the client);
  overriding `handle_error` would keep logs clean. The `Server` banner also discloses the Python
  version.
- **PoC (pre-fix, reproduced on the intermediate tree):** with a token configured,
  `GET /health` without `Authorization` → `200 {"status":"ok","model":"…"}`; a `POST /generate` with
  `Content-Type: text/plain` and a valid body → `200`; `input_ids:[true,2]` was accepted as `[1,2]`.
  All of these are now `401`/`415`/`422` at `c9f3ebe`.
- **Required Remediation:** all of the following are implemented at `c9f3ebe`: JSON Content-Type,
  `Origin`/`Host`/`Sec-Fetch-Site` checks, prompt cap, semaphore, socket timeout, authenticated
  `/health`, constant-time token, library-level `allow_remote`, empty `sys_version`. Residual
  recommendations: require a token even on loopback (or document the local-only assumption), override
  `handle_error` to keep stderr clean on client disconnects, and optionally add a connection cap.
- **Verification Proof:** `tests/integration/test_serving.py` (18 tests) covers 401/403/404/413/415/422,
  health auth, prompt cap, boolean rejection and real generation; §6.3 re-runs the live probes.

---

## 4. AUTOMATED SECURITY TOOLING LOG

All commands executed on 2026-12-02 with `/tmp/opencode/tce-venv/bin/python` (Python 3.12.16,
torch 2.15.0+cu132, CPU). The first table is the **base-commit** run (`bfc0497`); the second table is
the **re-audit of the remediation** at HEAD `c9f3ebe`, 2026-12-02.

| Tool / Command | Scope | Exit Code | Findings Summary |
| :--- | :--- | ---: | :--- |
| `python scripts/check_forbidden_apis.py` | AST scan of 131 files | `0` | 0 forbidden APIs (pickle/eval/unsafe `torch.load`/`shell=True`/`trust_remote_code`) |
| `bash scripts/scan_secrets.sh` | whole repo | `0` | 0 secret patterns matched |
| `python -m pytest tests/security -q` | adversarial suite | `0` | 21 passed in 4.61 s |
| `python -m pytest tests/integration/test_quantized_roundtrip.py -q` | AC-134 suite (incl. 7 tamper cases) | `0` | 10 passed in 4.00 s |
| `python -m pip_audit --strict` | editable project env | `1` | `distribution marked as editable` — the local project cannot be audited; **not a clean result** |
| `python -m pip_audit --strict -r <freeze minus project>` | 96 resolved packages | `0` | No known vulnerabilities found |
| `python -m ruff check .` | `src/`, `tests/`, `scripts/` | `0` | All checks passed (the `S603`/`S311` allowlist in `pyproject.toml` is intentional) |
| `python -m ruff check --select S src tests scripts` | bandit rules only | `1` | 2 new `S603` in `tests/performance/**` (fixed argv, `shell=False`, audited) + 1 pre-existing `S311` (allowlisted) |
| `python scripts/measure_decompose_memory.py --metric tensor --matrix 64 --order 2 --max-rank 4` | harness smoke test | `0` | `available=true`, `peak_bytes=165896`, JSON on stdout, no repo writes |
| PoC snippets in §3 | loader / CLI | — | `VULN-004` … `VULN-014` reproduced (OOM 14.4 GB attempt, random bias, NaN scales, backend fallback, traceback, extra tensor, deep JSON, profiler `KeyError`, `verify` mismatch) |
| `pytest tests/performance` | — | **not run** | Excluded by audit instruction (writes benchmark reports; measured by another agent) |

**Hygiene sweep:** `grep` for HTTP clients, `subprocess`, `Access-Control-Allow-Origin` in `src/`
returns no client, no shell invocation and no CORS header. `psutil` is declared in `pyproject.toml`.
There is no browser surface, so CSP/HSTS/X-Frame-Options/CORS are N/A.

### 4.1 Final verification at HEAD `1f24b06` (2026-12-02)

| Tool / Command | Scope | Exit Code | Findings Summary |
| :--- | :--- | ---: | :--- |
| `python -m pytest tests/security -q` | adversarial suite incl. the parametrised reserved-name test | `0` | **35 passed** in 6.06 s |
| `python -m pytest tests/integration/test_serving.py tests/integration/test_quantized_roundtrip.py -q` | serving + AC-134 | `0` | **28 passed** in 14.75 s (18 + 10) |
| `python -m ruff check .` | `src/`, `tests/`, `scripts/` | `0` | All checks passed |
| `python scripts/check_forbidden_apis.py` | AST scan of 134 files | `0` | 0 forbidden APIs |
| `python -m pip_audit --strict -r <freeze minus project>` | 96 resolved packages | `0` | No known vulnerabilities found (run before the final commit; `pyproject.toml` dependencies unchanged) |
| `python -m pip_audit --strict` | editable project env | `1` | `Dependency not found on PyPI … could not be audited` — still **not** a clean result for the project itself |
| Re-run PoCs in §6 | loader / CLI / serve | — | **`VULN-008` PASS** for `training`, `forward`, `_modules`, `training.weight` (load + CLI); all previously verified findings still pass |

The `SEC-FIX-001` PoC (VULN-004) now raises `ManifestSchemaError` at `load_compressed_model`; no
`torch.nn.Linear` allocation occurs. Via the CLI it renders `[FAIL] ManifestSchemaError` and exits `3`,
with no traceback. §6 lists every PoC result.

**Accepted advisories register:** none. `pip-audit` is not claimed clean for the editable project
itself (it was audited via the resolved freeze).

---

## 5. FINAL RELEASE SIGN-OFF

- **All `CRITICAL` findings resolved & verified:** `YES` (none found)
- **All `HIGH` findings resolved & verified:** `YES` — `VULN-004` **`VERIFIED (fixed at c9f3ebe,
  2026-12-02)`**; PoC re-run rejects the artifact at load, before any allocation; CLI exit `3`, no
  traceback
- **All `MEDIUM` findings resolved & verified:** `YES` — `VULN-001`, `VULN-002`, `VULN-005`, `VULN-006`,
  `VULN-007`, `VULN-017` and **`VULN-008` (`VERIFIED` at `1f24b06`)** verified; 0 open
- **`LOW` findings:** `VULN-010`, `VULN-013`, `VULN-016` verified; `VULN-012` partial (only the
  `q`-digest/`verify=False` residual); `VULN-003`, `VULN-015` accepted; `VULN-009`, `VULN-011`,
  `VULN-014` open
- **Ready for Production Delivery:** APPROVED FOR RESEARCH USE

**Conditions attached to this sign-off**

1. **Research use only.** This is not a production approval. The GPU/Triton paths are unverified
   (`AC-073` and the `GATE: GPU` tasks remain `[B]`), the end-to-end tests use a 2-layer randomly
   initialised Qwen2 model, and several AC anchors remain in the acceptance-matrix debt — no real
   pretrained checkpoint or external corpus has been validated here.
2. **`VULN-008` is verified at `1f24b06`.** `RESERVED_LAYER_COMPONENTS = frozenset(dir(torch.nn.Module()))`
   now uses the instance set; `training`, `forward`, `_modules` and `training.weight` are rejected at
   manifest validation with "collides with nn.Module", and the CLI renders `[FAIL] ManifestSchemaError`
   with exit `3` and no traceback. The regression test now renames the tensors/shapes/padding/rank and
   asserts the message; `cli.quantize`/`_swap_modules` also convert `add_module` collisions into typed
   errors as defence in depth.
3. **`VULN-017` is verified** (`c9f3ebe`) for the external/browser surface: health auth, JSON
   Content-Type, Origin/Host/Sec-Fetch-Site rejection, prompt cap, semaphore, timeout,
   `hmac.compare_digest`, library-level `allow_remote`, empty `sys_version`. Residual: the token is still
   optional on loopback (local unprivileged processes can call `/generate`) and `ThreadingHTTPServer`
   remains thread-per-connection with a 30 s timeout; do not expose it beyond `127.0.0.1` with
   `--allow-remote` on a shared host.
4. Open `LOW` findings: `VULN-009` (bare-soname `CDLL`, measurement harness), `VULN-011` (private
   profiler API fallback), `VULN-014` (`verify` does not run schema/quantization checks); `VULN-012`
   residual (`q` has no digest, so `verify=False` is unsafe for untrusted artifacts); `VULN-016` is
   fixed. None is CRITICAL/HIGH.
5. **The audited content is committed at `1f24b06`.** The §4.1 commands and §6 PoCs were re-executed
   there (35 security tests, 28 serving + quantized tests, ruff, forbidden-API scan, four reserved-name
   PoCs). Re-run them after any further change.
6. `pip-audit` must be run against the released environment (non-editable) in CI; the editable-project
   invocation fails and is not evidence of a clean dependency set.
7. The original v0.1.0 audit (`VULN-001` … `VULN-003`) remains a self-audit; this delta re-audit was an
   independent invocation, but the v0.1.0 corpus still needs a fresh independent pass.

The honest summary: the HIGH release blocker (`VULN-004`, artifact decompression bomb) is fixed and
re-verified; `VULN-005/006/007/010/012(binding)/013/016/017` are closed or reduced to documented
residuals; `VULN-008` is now genuinely fixed (instance-attribute set, four requested names rejected at
load and through the CLI with a typed error). With 0 CRITICAL/0 HIGH and all MEDIUM verified, the gate
is `APPROVED FOR RESEARCH USE`; production still requires GPU/real-model validation and the open AC
anchor debt.

---

## 6. REMEDIATION RE-AUDIT LOG (HEAD `1f24b06`, 2026-12-02)

Base `bfc0497` plus the remediation commits up to HEAD `1f24b06` in
`serialization/{manifest,loader}.py`, `core/io.py`, `quantizer/group_quantization.py`,
`runtime/{execution_engine,serving}.py`, `cli.py`, new `tests/integration/test_serving.py` +
`test_quantized_generation.py`, and new regression tests in `tests/security/test_artifact_security.py`.
Every PoC below was rebuilt from scratch on this tree; the suites were re-executed at HEAD after the
commits.

### 6.1 PoC matrix

| Finding | PoC re-run | Result |
| :--- | :--- | :--- |
| `VULN-004` | dense layer declared `60 000 × 60 000` with a 16×16 weight (with and without `tensor_shapes`) | **PASS** — `ManifestSchemaError` at load; no allocation attempted; CLI renders `[FAIL]` and exits `3` with no traceback |
| `VULN-005` | `has_bias=true` without a bias tensor; `has_bias=false` with one | **PASS** — `ManifestSchemaError` in both directions |
| `VULN-006` | `scales = NaN` with recomputed `scales_sha256` and file digest | **PASS** — `ManifestSchemaError` ("contains NaN or Inf") |
| `VULN-007` | `backend="bitsandbytes"` + `reference_fallback=true` | **PASS** — `ManifestSchemaError` at load |
| `VULN-008` | layer `0.__class__` | **PASS** — `ManifestSchemaError` at load (dunder) |
| `VULN-008` | coherent layer `training` / `forward` / `_modules` / `training.weight` (tensors, shapes, precision, padding and rank renamed with the layer) | **PASS** — all four rejected at `Manifest.model_validate` with `ManifestSchemaError` containing "collides with nn.Module"; CLI renders `[FAIL] ManifestSchemaError`, exit `3`, no traceback; legitimate numeric `"0"` still loads |
| `VULN-010` | 200 000-deep JSON array in `metadata` | **PASS** — `ManifestSchemaError` ("JSON nesting exceeds …") |
| `VULN-012` | extra `evil.extra` tensor; `record.tensors` pointing at another layer; tampered `q` | **PASS** for binding (`ManifestSchemaError` both); `verify=True` catches a tampered `q` via the file digest; **RESIDUAL**: `verify=False` accepts an in-range tampered `q` because `QuantRecord` has no `q_sha256` |
| `VULN-013` | `quantize_symmetric` with a NaN weight | **PASS** — `NumericalError` |
| `VULN-009` / `011` / `014` | unchanged code | **OPEN** — `VULN-014` re-confirmed (`bits=7`: load rejects, `verify_model_integrity` still `verified=True`) |
| `VULN-016` | MPO padding length / zero factor / `padded_out` mismatch | **PASS** — `ManifestSchemaError` for all three; CLI `[FAIL]` exit `3` |
| `VULN-017` | serve probes (see 6.3) | **PASS** — health 401/200, `text/plain` 415, evil Origin/Host/Sec-Fetch 403, 5000 ids 422, bool 422, legit 200, 6 concurrent → 4×200 + 2×429 |

### 6.2 Legitimate artifacts still load

| Artifact | Result |
| :--- | :--- |
| `nn.Sequential(Linear(16,16,bias=True), ReLU, Linear(16,8,bias=False))` (dense) | loads; `materialise("0")` is `(16,16)` with the stored bias |
| int8 group-quantized (`apply_policy`, `group_size=16`) | loads; `materialise("0")` → `QuantizedLinear`; `dense_weight()` finite; forward works |
| compressed Qwen2 tiny model (15 layers, 14 MPO) | loads; all MPO layers materialise as `MPOLinear` |
| `tests/integration/test_quantized_roundtrip.py` | 10 passed (numeric `"0"`/`"2"` names work: the earlier regex regression is fixed) |
| `tests/integration/test_quantized_generation.py` (AC-136) | 1 passed |
| Final re-execution at HEAD `1f24b06` | `pytest tests/security -q` → **35 passed**; `pytest tests/integration/test_serving.py tests/integration/test_quantized_roundtrip.py -q` → **28 passed**; `ruff check .` → 0; `check_forbidden_apis.py` → 0; four reserved-name PoCs → `ManifestSchemaError` + CLI exit `3` |

### 6.3 Serve surface probes (live `serve_in_thread`)

| Probe (at `c9f3ebe`) | Result |
| :--- | :--- |
| `GET /health` without token | `401` (was `200` pre-fix) |
| `GET /health` with `Bearer t0k` | `200 {"status":"ok"}` (no `model_id`) |
| `POST /generate` without token / wrong token | `401` |
| legitimate JSON generation | `200`, e.g. 2 prompt tokens + 2 generated = 4 ids |
| `Content-Type: text/plain` | `415` |
| `Content-Type: application/json; charset=utf-8` | `200` |
| `Origin: https://evil.example` | `403` |
| `Host: evil.example` | `403` |
| `Sec-Fetch-Site: cross-site` | `403` |
| loopback `Origin` / `Host: localhost` | `200` |
| 5000 `input_ids` | `422` (4096 cap) |
| `input_ids: [true, 2]` | `422` |
| `max_new_tokens` = 513 | `422` |
| 6 concurrent generations | `4×200 + 2×429` (semaphore 4) |
| generator raises `OSError("/etc/passwd…")` | `500 {"error":"generation_failed","detail":"OSError"}` — no path leak |
| response headers | `nosniff`, no CORS header, `Server: TensorCompactLocal/0.2 ` (Python version removed) |
| base-model loading | `load_local_model(..., local_files_only=True, trust_remote_code=False)`, `validate_model_dir` rejects `trust_remote_code=True`; no request field reaches a path |

### 6.4 Residual/new findings (full detail in §3)

- **`VULN-008` (MEDIUM, fixed at `1f24b06`):** `RESERVED_LAYER_COMPONENTS` now uses the **instance**
  set (`frozenset(dir(torch.nn.Module()))`), so `training`, `forward`, `_modules` (`_parameters`,
  `_buffers`) and `training.weight` are rejected at manifest validation with "collides with
  nn.Module". The four PoCs (coherent tensors/shapes/padding/rank) fail closed at load and the CLI
  exits `3` with no traceback; a legitimate numeric `"0"` still loads. The regression test now renames
  the tensors/shapes/padding/rank and asserts the message (the earlier false positive that passed via
  `E0703` is corrected), and `cli.quantize`/`_swap_modules` convert `add_module` collisions into typed
  errors as defence in depth.
- **`VULN-016` (LOW, fixed at `c9f3ebe`):** found on the intermediate tree (raw `zip(strict=True)`
  `ValueError`). `PaddingRecord._consistent_factors` enforces equal lengths, positive factors and
  `padded_* == prod(factors)`; all three mutations render `[FAIL] ManifestSchemaError` with exit `3`.
  Wrapping `_geometry_problems` defensively remains recommended.
- **`VULN-017` (MEDIUM, fixed at `c9f3ebe`):** the serve endpoint now rejects non-JSON content types,
  non-loopback `Origin`/`Host`/`Sec-Fetch-Site`, overlong prompts and boolean token ids, authenticates
  `/health`, uses `hmac.compare_digest`, caps generation concurrency at 4, times out sockets at 30 s,
  enforces `allow_remote` in the library and blanks `sys_version`. Residual: token optional on loopback
  (local unprivileged process can call `/generate`) and thread-per-connection without a connection cap;
  no path traversal/RCE was found.
- `MAX_LAYER_ELEMENTS = 1 << 30` (≈4 GiB fp32) is still a fixed constant rather than the `AC-144`
  available-memory budget; it is no longer exploitable as an amplification because the stored tensor
  must match the declared geometry. Tie it to the budget in a follow-up.

### 6.5 Final verification commands (HEAD `1f24b06`, 2026-12-02T16:17Z)

| Command | Exit | Output |
| :--- | ---: | :--- |
| `python -m pytest tests/security -q` | `0` | `35 passed in 6.06s` |
| `python -m pytest tests/integration/test_serving.py tests/integration/test_quantized_roundtrip.py -q` | `0` | `28 passed in 14.75s` (18 + 10) |
| `python -m ruff check .` | `0` | `All checks passed!` |
| `python scripts/check_forbidden_apis.py` | `0` | `OK: scanned 134 Python files, no forbidden APIs found.` |
| `bash scripts/scan_secrets.sh` | `0` | `OK: no secret patterns matched.` |
| CLI `quantize` on `training` / `forward` / `_modules` / `training.weight` | `3` each | `[FAIL] ManifestSchemaError`; no `Traceback`/`KeyError`/`AttributeError` in stdout+stderr |

**PoC verdicts:** PASS — `VULN-004`, `VULN-005`, `VULN-006`, `VULN-007`, `VULN-008` (all four
reserved names, coherent artifacts, load + CLI), `VULN-010`, `VULN-012` (name/shape binding),
`VULN-013`, `VULN-016`, `VULN-017`. Legitimate numeric layer `"0"` still loads. **Residual** —
`VULN-012` `verify=False` + in-range `q` tamper (no `q_sha256`).

**Sign-off:** `1f24b06` satisfies 0 CRITICAL / 0 HIGH / 0 open MEDIUM →
`APPROVED FOR RESEARCH USE`. Production remains blocked on GPU/real-model validation (`AC-073`,
`GATE: GPU` tasks `[B]`) and the open AC-anchor debt; the LOW residuals in §5 remain.
