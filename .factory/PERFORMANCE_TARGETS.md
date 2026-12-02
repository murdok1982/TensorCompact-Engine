# PERFORMANCE TARGETS

These are **research targets**, not guarantees or contractual promises. Every target must be
re-measured on the hardware tier it names and stored with its hardware fingerprint. A target without
a committed report is unmet.

## 1. Benchmark tiers

| Tier | Workload | Status on this host |
| :--- | :--- | :--- |
| T1 | Synthetic matrices, mathematical fixtures | **Verified** |
| T2 | Small pretrained model + real calibration corpus | **Not available** (no local checkpoint/corpus) |
| T3 | Medium model on consumer hardware | **Blocked** (15.4 GiB RAM, no GPU) |
| T4 | Larger models / dedicated GPU | **Blocked** (no CUDA) |

## 2. Targets by capability

| Capability | Target | Current evidence | Status |
| :--- | :--- | :--- | :--- |
| Reconstruction (no truncation) | fp32 ≤ 1e-6, fp64 ≤ 1e-12 | numerical suite | **MET** |
| Error accounting | `‖W−Ŵ‖² = Σεₖ²` | `test_error_accounting_identity` | **MET** |
| Peak allocation, 4096² d=3 | ≤ 8× dense bytes | 4.02× (AC-038) | **MET** |
| Peak RSS prediction | ≤ 25% relative error | 9.81% committed run (0.6–10% observed) | **MET** |
| Artifact integrity | 0 undetected tampering | security suite | **MET** |
| Deterministic plans | byte-identical YAML for equal input | planner tests | **MET** |
| Compression quality | measured ΔPPL/KL on a real corpus | tiny random fixture only | **UNMEASURED** |
| INT8/INT4 runtime memory | < dense footprint with a real kernel | reference path only | **NOT IMPLEMENTED** |
| MPO speedup at production batch | > 1× vs dense with quality preserved | random-weight aggressive rank only | **UNMEASURED** |
| GPU throughput | any claim | no CUDA device | **BLOCKED** |
| Tokens/second, prefill/decode | measured per model/tier | CPU tiny model only | **PARTIAL** |

## 3. Measurement rules

1. Warm-up runs are discarded; repeated runs report median/p90/std (see `docs/benchmarking/protocol.md`).
2. Peak VRAM uses `torch.cuda.max_memory_allocated()`; CPU peaks use the allocator-timeline harness.
3. Memory-prediction comparisons run in a fresh process (glibc arena reuse otherwise under-reports).
4. Parameter reduction, artifact bytes, latency and memory are reported separately — never as one
   “compression %”.
5. Random-weight results must be labelled as such and cannot support quality claims.
6. A GPU claim requires a GPU fingerprint and a GPU-gated test; “not run” is never reported as “pass”.

## 4. 2.0 gates

- T2 quality measurement on Qwen2.5-0.5B (or similar) with a pinned corpus and seed.
- A real INT8/INT4 kernel benchmark before any memory-saving claim.
- Triton/CUDA kernel correctness + speed on a CUDA runner.
- KV-cache measured vs analytic within 5% (`AC-017`).
- Statistical comparison against dense across batch sizes, with confidence intervals.

Until these exist, only the T1 numbers in `PERFORMANCE_BASELINE.md` are quotable.
