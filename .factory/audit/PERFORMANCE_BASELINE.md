# PERFORMANCE BASELINE

- **Date:** 2026-12-02
- **Host:** Linux 7.1.5, 8 logical cores, 15.4 GiB RAM, **no GPU**
- **Stack:** Python 3.12.16, torch 2.15.0, CPU device
- **Rule:** every number below has a command or a committed report; unmeasured claims are absent.

## 1. Reproducible reports in the repository

| Report | What it records | Current value |
| :--- | :--- | :--- |
| `reports/phase7/mpo_vs_dense.json` | dense vs MPO latency/params, random weights, batch 256 | see table below |
| `reports/phase7/tiny_model_e2e.json` | 2-layer Qwen2 fixture end-to-end | 21 760 → 5 440 params, 17 864 B artifact |
| `benchmarks/reports/phase1_decomposition_memory.json` | `AC-038` peak tensor bytes, 4096² fp32, d=3 | 269 549 608 B = **4.02× dense** (bound 8×) |
| `benchmarks/reports/memory_prediction.json` | `AC-018` predicted vs measured peak RSS | 409 495 142 B vs 372 895 744 B = **9.81%** error (≤25%) |
| `tests/integration/test_quantized_generation.py` | `AC-136` quantized generation + KL/top-1 delta | finite, reported in the test's JSON output |

## 2. Intra-layer CPU baseline (random weights, aggressive rank)

From `reports/phase7/mpo_vs_dense.json`:

| Layer | Params dense → MPO | Reduction | Dense ms | MPO ms | Speed ratio |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 512×512, r≤16 | 262 144 → 16 384 | −93.8% | 0.46 | 0.26 | 1.76× |
| 1024×1024, r≤16 | 1 048 576 → 32 768 | −96.9% | 2.13 | 0.37 | 5.72× |
| 1024×4096, r≤32 | 4 194 304 → 131 072 | −96.9% | 10.09 | 1.43 | 7.05× |
| 4096×4096, r≤32 | 16 777 216 → 262 144 | −98.4% | 45.34 | 2.66 | 17.0× |

**Caveats:** random weights at an aggressive rank maximise the advantage and destroy quality
(reconstruction error 94–98%). MPO's advantage shrinks as batch size grows. This is not a
quality-preserving benchmark and must not be quoted as one.

## 3. Verification timings (this host)

| Suite | Time |
| :--- | ---: |
| Full suite (285 tests) | ~86 s |
| Serving tests (16) | ~16 s |
| Quantized generation (1) | ~5 s |
| Performance memory tests (2) | ~13 s |

## 4. Memory findings

- The first `AC-038` measurement was **9.02×** dense. The cause was three full fp64 copies in the
  error metric, one fp64 copy per sweep step for the norm, and a redundant exact-shape `crop` copy.
  Chunked fp64 accumulation plus early release reduced it to **4.02×**.
- RSS prediction is sampling-based and varies between runs: observed relative errors of **0.6–10%**
  against the analytic estimator, always inside the 25% tolerance.
- Measurements that feed `AC-018`/`AC-038` run in a **fresh interpreter**; a second run in the same
  process reuses freed glibc arenas and under-reports RSS.

## 5. What is *not* measured

- GPU latency, VRAM, Triton kernel throughput, bfloat16 paths (no CUDA device).
- Pretrained-model quality (perplexity/KL) on a real corpus.
- INT8/INT4 kernel speedups: the reference path dequantizes before matmul and is not a fast path.
- Energy consumption.

Any 2.0 performance claim that depends on these is **unsupported** until a GPU runner and a real
checkpoint are available.
