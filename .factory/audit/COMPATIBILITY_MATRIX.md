# COMPATIBILITY MATRIX

Verified on 2026-12-02 against the current working tree. `Verified` means executed on this host;
`Best-effort`/`Unsupported` are explicit, not implied.

## 1. Python and platform

| Target | Status | Evidence / condition |
| :--- | :--- | :--- |
| Python 3.11 | **Supported** | CI matrix `install-py311`; `requires-python >=3.11,<3.13` |
| Python 3.12 | **Supported / verified here** | 250 tests on 3.12.16 |
| Python 3.13 | **Unsupported** | excluded in `pyproject.toml`; CI does not run it. Remove the cap only when the full matrix passes |
| Linux x86_64 | **Supported / verified** | this host |
| Linux aarch64 | Best-effort | no runner/test evidence |
| macOS | Best-effort | CPU-only, untested |
| Windows | **Unsupported** | no CI, POSIX assumptions in paths/fsync |

## 2. Runtime and hardware

| Component | Status | Notes |
| :--- | :--- | :--- |
| CPU execution (eager) | **Verified** | all 250 tests |
| CPU `torch.compile` | Best-effort | smoke-gated backend; no speed claim |
| CUDA | **Blocked** | no device; `AC-073`, `AC-017` remain `[B]` |
| Triton | **Blocked** | code path exists, never executed on hardware |
| bfloat16 / float16 | Partially verified | reference paths only; GPU numerics untested |
| RAM pre-flight | Verified | analytic estimator + refusal (`AC-013`) |
| KV-cache analytic estimate | Verified on CPU formula | measurement vs analytic is GPU-blocked (`AC-017`) |

## 3. Model architectures

| Model family | Adapter | Verification |
| :--- | :--- | :--- |
| Qwen2 / Qwen2.5 | `qwen2`, `qwen2_5`, `qwen2_moe` | tiny Qwen2 fixture end-to-end |
| Llama / Llama 3.x | `llama` | adapter discovery only; no real checkpoint |
| Mistral | `mistral` | adapter discovery only |
| Phi / Phi-3 | `phi`, `phi3` | adapter discovery only |
| SmolLM, other decoders | — | **Unsupported** until an adapter + test exists |
| Encoder-only / encoder-decoder / vision / MoE-aware compression | — | **Unsupported** (documented) |

## 4. Artifact format

| Item | Status |
| :--- | :--- |
| Format `tensorcompact-mpo` v1.0 | Verified, fail-closed loader |
| Dense, MPO and quantized layers | Verified |
| Quantization metadata (bits/scheme/group/backend/digests) | Verified round-trip + tamper tests |
| Padding/rank/precision metadata | Verified |
| SHA-256 integrity | Verified |
| Digital signatures | **Not implemented** (roadmap) |
| Unknown-field acceptance | Rejected (`extra="forbid"`); migrations are explicit |
| `pytorch_model.bin` / pickle | **Refused** |

## 5. Quantization

| Format | Status |
| :--- | :--- |
| FP32 / FP16 / BF16 storage policy | Verified (storage/precision metadata) |
| INT8 / INT4 affine + symmetric | **Reference path verified** (dequantize → matmul) |
| NF4 | Reference path verified |
| FP8 / MXFP4 | **Not implemented** (research backlog) |
| Optimized quantized kernels | **Not implemented** — do not claim memory/latency savings |

## 6. CLI and API

| Surface | Status |
| :--- | :--- |
| `doctor, inspect, profile, plan, compress, heal, quantize, evaluate, bench, compare, resume, verify, serve, version, selftest` | Implemented; help/exit-code tests |
| `serve` | Verified real generation; requires `--base-model`; loopback + optional bearer |
| OpenAI-compatible API | **Not implemented** |
| `optimize, kernels, benchmark, export, migrate` | **Not implemented / not exposed** |
| Python SDK | Implemented for serialization, runtime, optimizer, surgeon, quantizer, healing |
