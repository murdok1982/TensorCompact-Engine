# RESEARCH BACKLOG

Established mathematics is separated from novel hypotheses. Nothing in this file may enter the stable
path without: mathematical review → reference implementation → numerical tests → quality evaluation →
performance evaluation → independent verification.

## 1. Tensor decompositions

| Item | Hypothesis / question | Entry criteria | Status |
| :--- | :--- | :--- | :--- |
| Randomized TT-SVD | approximate leading singular subspaces cheaply with controlled error | reference equality vs exact TT-SVD within a stated probabilistic bound; seeded reproducibility | **Reference implementation exists** (randomized SVD); TT variant not integrated |
| Iterative / ALS TT refinement | reduce truncation error at fixed ranks | weighted objective non-increasing; reject non-improving sweeps | **Reference implementation exists** (`decomposers/iterative.py`) |
| Block TT-SVD | better memory/speed for very large layers | peak-memory bound + reconstruction tests | Not implemented |
| Tensor Ring | more expressive topology at equal parameter budget | parameter/error comparison vs TT on identical fixtures; stable rank selection | **Research only** — no code |
| Hierarchical Tucker | logarithmic-rank storage for high-order tensors | implementation + error bounds + memory proof | **Research only** — no code |
| Adaptive rank per bond | allocate rank where sensitivity is highest | sensitivity-aware selection + deterministic plan | Partially implemented (`energy`/`tolerance` policies) |
| Shape/order search with FLOP objective | minimise runtime, not only parameters | measured latency correlation on ≥3 shapes | Cost model exists; latency correlation unmeasured |

## 2. Quantization

| Item | Hypothesis | Entry criteria | Status |
| :--- | :--- | :--- | :--- |
| INT8/INT4 production kernels | real memory/latency savings without dequantizing first | kernel correctness vs reference + measured speed/memory on CPU and GPU | Not implemented |
| FP8 (E4M3/E5M2) | better quality/size than INT8 on supported hardware | dtype support probe + numerical error bounds + GPU validation | Not implemented |
| MXFP4 research adapter | block scaling for very low bit width | codebook + error bounds + honest unsupported errors | Not implemented |
| Activation-aware / outlier-aware quantization | protect high-sensitivity channels | calibrated error reduction vs uniform, measured on held-out corpus | Not implemented |
| Quantized KV cache | reduce decode memory | measured bytes + quality delta + fallback | Not implemented |
| Mixed-precision policy search | per-layer precision under a budget | Pareto plan + deterministic output | Policy engine exists; search not calibrated |

## 3. Inference kernels and runtime

| Item | Hypothesis | Entry criteria | Status |
| :--- | :--- | :--- | :--- |
| Fused MPO contraction kernel | avoid intermediate materialisation and launch overhead | Triton/CUDA implementation + CPU reference + GPU benchmark | CPU reference path exists; GPU blocked |
| Adaptive kernel planner | pick eager vs compiled vs Triton per shape | cost model validated against measurements; can choose eager when faster | Registry/probing exists; planner heuristic only |
| Dynamic batching / scheduler | throughput under concurrent requests | request scheduler + memory-aware limits + load test | Not implemented |
| Prefix caching / paged KV cache | reuse across requests | correctness + measured hit-rate benefit | Not implemented |
| Streaming generation with cancellation/backpressure | safe long-running requests | protocol + timeout tests | Token streaming not implemented |
| OpenAI-compatible API | interoperability | endpoint contract + auth + real inference tests | Not implemented |

## 4. Quality recovery

| Item | Hypothesis | Entry criteria | Status |
| :--- | :--- | :--- | :--- |
| Recovery planner | spend training on the most damaged layers | per-layer degradation ranking + measured recovery per compute | Not implemented |
| Intermediate-representation distillation | better recovery than logit-only | measured ΔPPL/KL vs logit baseline on a real corpus | Hook exists; unmeasured |
| Selective layer recovery | avoid full-model fine-tuning | quality/compute Pareto evidence | Not implemented |

## 5. Governance

- Novel methods must be labelled as hypotheses in docs and code.
- No “learned compression policy” claim without a reproducible training/eval protocol.
- Any result produced on random weights is plumbing evidence, never a quality result.
- Research code must not be reachable from the default CLI until it passes the entry criteria.
