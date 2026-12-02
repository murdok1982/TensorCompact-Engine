# RELEASE READINESS — TENSORCOMPACT-ENGINE 2.0

- **Assessed:** 2026-12-02
- **Verdict:** `NOT RELEASE-READY FOR 2.0` — research preview on CPU only.
- This document is intentionally stricter than the v0.1.0 “research preview” sign-off.

## Gate checklist

| # | Gate | Status | Evidence / blocker |
| ---: | :--- | :--- | :--- |
| 1 | All critical functional defects fixed | **PASS (working tree)** | serving, `quantize --out`, quantized metadata; see `audit/BASELINE_AUDIT.md` |
| 2 | All mandatory ACs have evidence | **FAIL (close)** | 138/144 verified; 4 unannotated (AC-106/125/147/202), 2 GPU-blocked (`ACCEPTANCE_MATRIX.md`) |
| 3 | Compression produces reloadable artifacts | **PASS** | integrity + round-trip tests |
| 4 | Quantization persists and reloads | **PASS** | 10 round-trip/tamper tests + 1 generation test |
| 5 | Serving performs genuine inference | **PASS** | 11 HTTP tests with real greedy generation |
| 6 | Existing artifacts remain compatible | **PASS** | format v1.0, explicit migrations; no breaking change |
| 7 | CPU execution validated | **PASS** | 236 tests on this host |
| 8 | GPU capabilities accurately reported | **PASS (honest)** | CUDA/Triton reported unavailable; tasks `[B]` |
| 9 | Mathematical invariants pass | **PASS (tested subset)** | numerical suite; AC-032 identity |
| 10 | Real pretrained model evaluated | **FAIL** | only a random 2-layer fixture |
| 11 | Quality degradation measured | **FAIL** | no real corpus/checkpoint |
| 12 | Memory measurements reproducible | **PASS** | committed reports; 0.6–10% RSS variance documented |
| 13 | Independent security sign-off, 0 CRITICAL/HIGH | **PASS (research use)** | `APPROVED FOR RESEARCH USE` at code `1f24b06`, 0 CRITICAL / 0 HIGH |
| 14 | Documentation matches behaviour | **PARTIAL** | README/CHANGELOG updated; AC anchors still drifted |
| 15 | CI passes on supported environments | **PARTIAL** | local gate passes; CI not executed in this session |
| 16 | No open CRITICAL/HIGH security finding | **PASS** | independent re-audit: 0 CRITICAL / 0 HIGH / 0 MEDIUM open |
| 17 | Python 3.13 support | **N/A** | explicitly unsupported until CI matrix passes |
| 18 | SBOM + dependency audit | **PARTIAL** | `pip-audit` clean on resolved freeze; SBOM not generated |

## Release blockers (ordered)

1. **Re-anchor the acceptance matrix** (TD-01). 4 rows remain (metadata, full healing resume, compile toggle, docstring gate); 138/144 are anchored and executed.
2. ~~Independent security re-audit~~ — **done** (`APPROVED FOR RESEARCH USE`, 0 C/H). Low residuals
   (`VULN-009/011/012/014`) remain tracked in the debt register.
3. **Tier-2 evaluation**: one real pretrained model, pinned corpus, measured perplexity/KL before and
   after compression and quantization.
4. **GPU validation**: `AC-073` (Triton) and `AC-017` (KV-cache) require a CUDA runner; until then the
   GPU paths must remain disabled.
5. **Dependency/SBOM gate**: generate an SBOM and run `pip-audit` against a resolved environment in CI.

## What may be claimed today

- The CPU reference implementation is tested (236 tests), lint/type clean, and fails closed on
  malformed or hostile artifacts.
- The decomposition error identity, memory bound and quantization round-trip are measured and
  reproducible.
- Compressed artifacts reload and generate; quantization is a **reference path**.

## What must not be claimed

- GPU acceleration, Triton speedups or bfloat16 production readiness.
- Quality preservation on real models (only random-fixture plumbing is measured).
- INT8/INT4/NF4 memory or latency savings.
- Production readiness, multi-tenant serving or OpenAI API compatibility.
- Tensor Ring / Hierarchical Tucker / FP8 / MXFP4 capabilities.

## Path to 2.0 (next executable phases)

1. AC re-anchoring + `--check-ac-anchors` CI gate (Phase 0 completion).
2. SBOM + resolved dependency audit (the independent sign-off is complete).
3. Tier-2 benchmark lab (small pretrained model + corpus) on CPU.
4. Real quantized kernels with CPU reference tests.
5. GPU runner: Triton/CUDA kernels, KV-cache validation, VRAM accounting.
6. Runtime scheduler, streaming and optional OpenAI-compatible endpoint.
7. Research track promotions from `RESEARCH_BACKLOG.md` only after entry criteria pass.
