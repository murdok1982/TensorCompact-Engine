# BASELINE AUDIT — TensorCompact-Engine

- **Date:** 2026-12-02
- **Audited commit:** `bfc0497` (v0.1.0 + the three closed backlog tasks) plus the uncommitted
  Phase-0 repairs described in §4.
- **Host:** Linux 7.1.5, x86_64, 8 logical cores, 15.4 GiB RAM, **no CUDA device**.
- **Runtime:** Python 3.12.16, torch 2.15.0 (CUDA build, CPU device), transformers 5.25.0.
- **Working interpreter:** `/tmp/opencode/tce-venv/bin/python` (the in-repo `.venv` cannot be
  recreated on this exFAT mount because symlinks are not permitted; this is an environment limit,
  not a project defect).

## 1. Commands executed

| Command | Exit | Result |
| :--- | ---: | :--- |
| `pytest -q` | `0` | **250 passed** (unit 51 · numerical 72 · integration 90 · security 35 · performance 2) |
| `ruff format --check .` | `0` | all files formatted |
| `ruff check .` | `0` | All checks passed |
| `mypy` (strict) | `0` | no issues in 134 checked files |
| `python scripts/validate_contracts.py` | `0` | 32/32 checks (after the Phase-0 security re-audit) |
| `python scripts/check_forbidden_apis.py` | `0` | 131+ Python files, no forbidden APIs |
| `bash scripts/scan_secrets.sh` | `0` | no secret patterns |
| `pip-audit --strict -r <freeze minus project>` | `0` | 96 resolved packages, 0 known CVEs |
| `pip-audit --strict` (editable project) | `1` | refused by pip-audit (“editable”); **not** evidence of cleanliness |
| `pytest tests/performance -q -m performance` | `0` | 2 passed; both reports regenerated |

## 2. What is implemented and verified

- Tensorisation, shape search, TT-SVD with exact error accounting, activation-aware weighted
  decomposition, low-rank/randomized/iterative decomposers.
- `MPOLinear` with autograd, dtype policy and a no-dense-reconstruction guarantee.
- Sensitivity profiling, deterministic planner, model surgeon (Llama/Qwen2/Mistral/Phi adapters),
  streaming compression, artifacts with SHA-256 integrity and a fail-closed loader.
- Healing (SFT, logit/top-k distillation, resume), reference quantization (int8/int4/NF4), runtime
  grafting, prefill/decode timing, greedy generation parity with Transformers.
- CLI with 15 commands, experiment tracking, benchmarks, contract validation and security scanners.
- **New in Phase 0:** genuine HTTP serving (real generation, not a 503 stub), quantized generation
  measurement, quantized artifact metadata round-trip, memory-measurement harness.

## 3. Defects found during reconnaissance

| ID | Defect | Severity | Status |
| :--- | :--- | :--- | :--- |
| BA-01 | `serve` never built a generator: every `/generate` returned `503 no_model_loaded` | HIGH (functional) | **FIXED** — real greedy generation, `--base-model` mandatory, 11 tests |
| BA-02 | `quantize --out` accepted but ignored the output path | HIGH (functional) | **FIXED** — writes a loadable artifact |
| BA-03 | Quantization metadata was not persisted/revalidated | HIGH (integrity) | **FIXED** — `QuantRecord` + load-time validation |
| BA-04 | Manifest `in_features`/`out_features` trusted → 14.4 GB decompression bomb | HIGH (security) | **FIXED** — geometry binding + `MAX_LAYER_ELEMENTS` |
| BA-05 | `has_bias`, non-finite scales, backend fallback, layer names not cross-checked | MEDIUM (fail-open) | **FIXED** — 6 regression tests |
| BA-06 | Project URLs pointed at a non-existent GitHub organization | LOW (metadata) | **FIXED** |
| BA-07 | 116/144 AC anchors named planned test files that do not exist | HIGH (traceability) | **PARTIAL** — matrix generated, 1 re-pointed; 36 anchor-gaps + 74 unannotated remain |
| BA-08 | GPU/Triton backends and KV-cache measurement unvalidated | BLOCKED | `[B]` — no CUDA device |
| BA-09 | Python 3.13 excluded from `requires-python` and CI | ACCEPTED | Documented unsupported until the CI matrix runs it |
| BA-10 | `tensorcompact verify` can accept an artifact the loader rejects | LOW | Open (`VULN-014`) |

## 4. Phase-0 repairs applied in this audit

1. `runtime/serving.py` + `cli.serve`: real inference, mandatory base model, request validation,
   bearer token, body and `max_new_tokens` limits, no path leakage.
2. Loader hardening: layer geometry vs stored tensors, bias binding, exact tensor sets, cap,
   finite quantization parameters, strict backend availability, MPO core validation.
3. Layer-name validator and `add_module`/`_modules` registration (no attribute shadowing).
4. Typed handling of deeply nested JSON.
5. Symmetric quantization non-finite guard.
6. `tensorcompact quantize --out` persistence and artifact round-trip.
7. Acceptance-matrix generator and `AC-032` anchor correction.
8. Metadata URLs corrected to the real repository.

## 5. Verdict

The CPU reference path is coherent and executable. The Phase-0 functional/security defects above are
closed and the independent auditor signed off `APPROVED FOR RESEARCH USE` (0 CRITICAL / 0 HIGH) at
code `1f24b06`. The project is **not release-ready for 2.0**: GPU paths are blocked, no real pretrained model has been evaluated, the
acceptance matrix exposes 110 rows that still need re-anchoring, and `pip-audit` has not been run
against the editable project itself.
