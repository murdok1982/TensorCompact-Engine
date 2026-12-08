<!-- MRDK-README-NOTICE -->
> **MuRDoK · Aviso comercial** — Licencia detectada: **Apache-2.0**.  
> Para licencias comerciales, soporte, despliegue privado o autorización: **gustavolobatoclara@gmail.com** · **+34 744 641 369**.  
> La licencia Apache-2.0 permite uso comercial con sus condiciones; este aviso ofrece contacto para aportaciones, soporte y servicios.  
> Este aviso no sustituye la licencia del repositorio ni los derechos de terceros.

---

# TensorCompact-Engine

**Tensor-network (MPO) compression, quality healing and local inference for Large Language Models.**

[![status](https://img.shields.io/badge/status-v0.1.0%20research%20preview-yellow)]() [![tests](https://img.shields.io/badge/tests-289%20passing-brightgreen)]() [![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)]() [![license](https://img.shields.io/badge/license-Apache--2.0-lightgrey)](LICENSE)

> **Honest status.** v0.1.0 is a *research preview*: the full pipeline works and is tested end-to-end
> on CPU, but it has **not** been validated on multi-billion-parameter models (this machine has no GPU
> and 15 GiB of RAM). Every number in this README was measured on the hardware listed in
> [Measured results](#10-measured-results). Nothing here is copied from a paper.
>
> **2.0 program — Phase 0.** The baseline audit, acceptance matrix, performance targets, research
> backlog and release-readiness verdict live in [`.factory/audit/`](.factory/audit/) and
> [`.factory/RELEASE_READINESS.md`](.factory/RELEASE_READINESS.md). Phase 0 closed two functional
> defects (serving never built a generator; `quantize --out` was ignored) and a HIGH
> artifact-decompression finding. The project is **not** production-ready: GPU paths, real-model
> quality evaluation and the remaining AC anchors are still open.

---

## Table of contents

1. [What this is](#1-what-this-is)
2. [The quantum technique, explained](#2-the-quantum-technique-explained)
3. [How a weight matrix becomes a tensor train](#3-how-a-weight-matrix-becomes-a-tensor-train)
4. [Why this can be both smaller *and* faster](#4-why-this-can-be-both-smaller-and-faster)
5. [Activation-aware compression](#5-activation-aware-compression)
6. [The full pipeline](#6-the-full-pipeline)
7. [Architecture](#7-architecture)
8. [Installation](#8-installation)
9. [Usage](#9-usage)
10. [Measured results](#10-measured-results)
11. [Limitations (read this)](#11-limitations-read-this)
12. [Security & privacy](#12-security--privacy)
13. [Project layout](#13-project-layout)
14. [Development](#14-development)
15. [Citation & license](#15-citation--license)

---

## 1. What this is

TensorCompact-Engine takes a decoder-only language model and **replaces selected weight matrices with
Matrix Product Operators (MPOs)** — a tensor-network representation borrowed from quantum many-body
physics. An MPO stores the same linear map as a chain of small tensors instead of one big matrix:

```
dense layer (4096 × 4096)            MPO layer (chain of d small cores)
┌───────────────────────┐            ┌───┐ ┌───┐ ┌───┐ ┌───┐
│                       │            │ G₁│─│ G₂│─│ G₃│─│ G₄│
│   16 777 216 numbers  │    ──►     └───┘ └───┘ └───┘ └───┘
│                       │            512+512+512+512 = 2 048 numbers
└───────────────────────┘            (bonds r = 32 shown as the ─ links)
```

The framework then:

* **measures** which layers tolerate compression (sensitivity profiling),
* **plans** a per-layer rank allocation under your quality/memory/latency budget,
* **compresses** with TT-SVD or an activation-aware variant,
* **heals** the damage with knowledge distillation,
* **quantizes** dense layers, keeping MPO cores in a safe dtype and writing the
  quantization parameters (bits, scheme, group size, scale/zero-point digests) into the manifest,
* **verifies** integrity, **benchmarks**, and **serves** the result locally.

```mermaid
flowchart LR
  A[inspect] --> B[profile sensitivity]
  B --> C[plan]
  C --> D[compress MPO]
  D --> E[heal / distill]
  E --> F[quantize]
  F --> G[evaluate & bench]
  G --> H[serve]
```

### What is actually different here

| Common practice | This engine |
| :--- | :--- |
| "70% compression" as one number | Four separate metrics: parameters, bytes, runtime memory, latency |
| Assume fewer parameters ⇒ faster | Cost model + mandatory measurement; reports when the compressed model is **slower** |
| Claim whitening is globally optimal | Proves it for **matrix** ranks, and explicitly labels the **tensor**-rank case a heuristic with a measured regret |
| One fixed tensorisation per layer type | Enumerates `d ∈ {2,3,4}` factorisations, scores them, and filters shapes that cannot even hold the requested bond rank |
| Silent fallbacks | Unavailable backend ⇒ typed error; substitution is recorded in the result |

---

## 2. The quantum technique, explained

### 2.1 Why "quantum-inspired"?

Tensor networks were invented to describe **quantum many-body states**: a system of `n` quantum
particles has `2ⁿ` amplitudes, which is impossible to store. The insight that made physics tractable
is that physically relevant states are not arbitrary — their correlations are **local** and can be
factored into a chain of small tensors (a *Matrix Product State*).

A weight matrix has exactly the same problem: `4096 × 4096 = 16.7M` numbers, but the map it implements
is far from arbitrary. If the matrix has low-rank **correlation structure**, a tensor-network
factorisation captures it with far fewer parameters. Quantum-inspired compression applies the physics
machinery (MPS/MPO decomposition, bond dimension, SVD truncation) to neural network weights.

The key object: an **MPO** is the operator-valued version of an MPS — it maps a vector to a vector,
just like a matrix, but is stored as a chain of tensors.

### 2.2 Bond dimension = the compression knob

```
                    bond r₁        bond r₂        bond r₃
                      │              │              │
        ┌─────┐    ┌──────┐      ┌──────┐      ┌──────┐    ┌─────┐
  x ───►│ G₁  │───►│  G₂  │─────►│  G₃  │─────►│  G₄  │───►│ G_d │───► y
        └─────┘    └──────┘      └──────┘      └──────┘    └─────┘
         m₁×n₁      m₂×n₂         m₃×n₃         m₄×n₄
```

Each core `Gₖ` has shape `(r_{k-1}, mₖ, nₖ, rₖ)`. The **bond ranks** `r` control the trade-off:

* `r = 1` → the layer is a pure Kronecker product (tiny, but only represents separable maps),
* `r = min(mₖnₖ, …)` → exact reconstruction (no compression),
* in between → a controlled approximation whose error is measured exactly.

Parameter count: **`Σₖ r_{k-1}·mₖ·nₖ·rₖ`** instead of `M·N`. For a `4096×4096` matrix factorised as
`64×64 × 64×64` with bond rank 32, that is `2 × 32 × 4096 = 262 144` numbers instead of 16 777 216 —
a 98.4% reduction in **storage**.

---

## 3. How a weight matrix becomes a tensor train

### 3.1 Tensorise

Split the dimensions into factors: `M = m₁·m₂·…·m_d`, `N = n₁·n₂·…·n_d`, then

```
W (4096 × 4096)  ──reshape──►  (64, 64, 64, 64)  ──permute──►  (m₁,n₁,m₂,n₂) = (64,64,64,64)
                                  ▲ view, no copy                ▲ this one IS a copy
```

> The permute is a real memory cost and is included in every memory estimate
> (`ADR-002`). Treating it as free is the classic implementation bug.

### 3.2 TT-SVD (sequential SVD)

```
C₀ = 𝓦
for k = 1 … d−1:
    Xₖ = reshape(C_{k−1}, (r_{k−1}·pₖ, rest))     # pₖ = mₖ·nₖ
    U, Σ, Vᵀ = svd(Xₖ)
    drop singular values below the policy        # fixed rank | energy | tolerance | budget
    Gₖ = U[:, :rₖ]  →  (r_{k−1}, mₖ, nₖ, rₖ)
    Cₖ = Σ[:rₖ]·Vᵀ[:rₖ]
G_d = C_{d−1}
```

**The error is not estimated — it is an identity.** For the left-canonical construction,

```
‖W − Ŵ‖²_F  =  Σₖ εₖ²          (εₖ = discarded mass at step k)
```

This repository asserts that identity in the test suite (`tests/numerical/test_tt_svd.py`), which
means a bug in the residual update shows up as a numerical mismatch instead of a mysterious quality
drop.

### 3.3 Rank policies

| Policy | You specify | Use when |
| :--- | :--- | :--- |
| `fixed` | `max_rank = χ` | predictable artifact size |
| `energy` | retained energy `η` (e.g. 0.99) | quality-driven, default |
| `tolerance` | relative Frobenius tolerance `ε` | reproducing a paper's error target |
| `budget` | total parameter budget | fitting a hard size target |

---

## 4. Why this can be both smaller *and* faster

There are three independent effects, and conflating them is how compression claims go wrong.

### 4.1 Smaller storage — always true at fixed rank

`params = Σ r_{k-1} m_k n_k r_k` grows **linearly** in the bond rank, while the dense matrix grows as
`M·N`. Halving `r` halves the MPO's parameters.

### 4.2 Faster inference — *conditional*, and measured

An MPO forward pass is a chain of `d` small contractions. Its FLOP count is

```
2·B · Σₖ (∏_{j≤k} mⱼ) · nₖ · r_{k−1} · rₖ          vs          2·B·M·N   for the dense matmul
```

When the bond ranks are small relative to the site dimensions, the MPO does **dramatically less work**.
When ranks are large, it does **more** — and this engine will tell you so rather than hide it.

On this CPU (8 cores, batch = 256 tokens), the `torch.einsum` contraction path measured:

| Layer | Dense params | MPO params | Parameter cut | Dense ms | MPO ms | Speed ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512, r ≤ 16 | 262 144 | 16 384 | **−93.8%** | 0.46 | 0.26 | **1.76× faster** |
| 1024 × 1024, r ≤ 16 | 1 048 576 | 32 768 | **−96.9%** | 2.13 | 0.37 | **5.72× faster** |
| 1024 × 4096, r ≤ 32 | 4 194 304 | 131 072 | **−96.9%** | 10.09 | 1.43 | **7.05× faster** |
| 4096 × 4096, r ≤ 32 | 16 777 216 | 262 144 | **−98.4%** | 45.34 | 2.66 | **17.0× faster** |

> **Read this before quoting those numbers.** They are measured with *random* weights at a **very
> aggressive rank**, which is the best case for speed and the worst case for quality: the
> reconstruction error on random Gaussian weights is 94–98%, i.e. unusable. Speed and quality are
> two ends of the same rank knob. Real LLM matrices have decaying spectra, so you get far better
> quality at the same rank — which is exactly why the framework ships a sensitivity profiler instead
> of a fixed rank table. Note also that the MPO's advantage shrinks with larger batches, because the
> dense matmul amortises its weights while the MPO's cost stays proportional to `B`.

### 4.3 Faster "training" — in the sense that matters

Compression does not make pre-training faster. What this engine speeds up:

* **Fine-tuning / healing** — you train 2–5% of the parameters (the MPO cores plus selected biases)
  instead of the full model, on a single CPU or consumer GPU. `healing` freezes everything else,
  and the test suite asserts that only declared components receive gradients.
* **Distillation** — the teacher's logits are cached to disk once and replayed, so the teacher is
  never re-run per epoch.
* **Iteration** — sensitivity profiling, planning and compression are resumable and deterministic,
  so a 4-hour job that dies at minute 200 restarts from the last completed block.

---

## 5. Activation-aware compression

Plain SVD treats every input direction as equally important. Real LLM activations are not: a few
channels carry enormous magnitude. TensorCompact-Engine therefore supports a weighted objective

```
min_Ŵ  Tr[(W − Ŵ) H (W − Ŵ)ᵀ],        H = E[x xᵀ] + λI = L Lᵀ
```

which is equivalent to `‖W L − Ŵ L‖²_F`. Decomposing `B = W L` and solving back with a **triangular
solve** gives a strictly better approximation of the layer's *function* than plain SVD.

**A precise claim, and a precise non-claim** (this distinction is enforced in code):

* **Matrix ranks:** the whitened solution is the *exact global optimum* of the weighted objective.
  Proof in [`docs/mathematical-foundations/weighted-svd.md`](docs/mathematical-foundations/weighted-svd.md).
* **Tensor ranks:** the set of low-TT-rank matrices is **not** invariant under right multiplication by
  `L⁻¹`, so the whitened TT-SVD is a heuristic. The engine reports `weighted_error_regret` against the
  matrix-optimal solution and refuses to claim optimality.

---

## 6. The full pipeline

```mermaid
sequenceDiagram
    autonumber
    participant U as You
    participant HW as hardware
    participant P as profiler
    participant O as optimizer
    participant S as surgeon
    participant M as math
    participant R as runtime

    U->>HW: tensorcompact doctor
    HW-->>U: CPU/RAM/GPU + capability reasons
    U->>P: profile --model --calib
    P->>P: hooks on q,k,v,o,gate,up,down
    P-->>U: sensitivity_report.json (ΔPPL, KL per rank)
    U->>O: plan --sensitivity --target-reduction
    O->>O: candidates → cost model → constraints → Pareto
    O-->>U: compression_plan.yaml (deterministic, hashed)
    U->>S: compress --plan
    loop one block at a time (streaming)
        S->>M: optimize_tensorization(M, N)
        M-->>S: factors + padding + estimated cost
        S->>M: tt_svd / activation_aware_mpo
        M-->>S: cores + per-step error
        S->>S: replace layer → MPOLinear
    end
    S-->>U: safetensors + manifest.json + SHA-256
    U->>R: serve / bench
    R-->>U: tokens, latency, KV-cache bytes
```

Every stage is resumable and every artifact is content-hashed. A crash can never leave a half-valid
artifact: writes go to a staging directory and are atomically renamed.

---

## 7. Architecture

```mermaid
graph TB
  CLI[cli.py · 15 commands] --> SDK[public SDK]
  SDK --> HW[hardware/]
  SDK --> MATH[math/]
  SDK --> PROF[profiler/]
  SDK --> OPT[optimizer/]
  SDK --> SURG[surgeon/]
  SDK --> HEAL[healing/]
  SDK --> QUANT[quantizer/]
  SDK --> RT[runtime/]
  SDK --> BENCH[benchmarks/]
  MATH --> DEC[decomposers/]
  PROF --> MATH
  OPT --> MATH
  SURG --> MATH
  HEAL --> MATH
  QUANT --> MATH
  RT --> MATH
  RT --> SER[serialization/]
  SER --> SEC[security/]
  BENCH --> RT
  BENCH --> EXP[experiments/]
```

Enforced by tests (`tests/security/test_hardening.py`): `runtime/` never imports `surgeon/`,
`optimizer/` or `healing/`; `math/` never imports orchestration; **no module imports an HTTP client**.

---

## 8. Installation

### Requirements

| Component | Requirement |
| :--- | :--- |
| Python | **3.11 or 3.12** (`3.13+` untested; `3.14` unsupported) |
| PyTorch | `>= 2.9, < 3` (CPU wheel is fine) |
| OS | Linux x86_64 (other POSIX: best-effort) |
| GPU | Optional (Triton / bf16 / bitsandbytes) |

### From source

```bash
git clone https://github.com/murdok1982/TensorCompact-Engine.git
cd TensorCompact-Engine

python3.12 -m venv .venv && source .venv/bin/activate

# CPU-only PyTorch keeps the download small (~200 MB instead of ~2 GB)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Core install (math + runtime + CLI, no Transformers)
pip install -e .

# With Hugging Face integration (needed for real models)
pip install -e ".[hf]"

# Everything: dev tools, HF, reference checks
pip install -e ".[dev,hf,reference]"
```

Verify:

```bash
tensorcompact doctor
tensorcompact version
python -m pytest -q -m "not gpu and not slow"   # 289 tests
```

### Optional extras

| Extra | Adds | Needed for |
| :--- | :--- | :--- |
| `hf` | `transformers` | loading/generating real models |
| `gpu` | `triton` | GPU contraction kernels (not yet verified) |
| `bnb` | `bitsandbytes` | native NF4/INT4 kernels |
| `reference` | `scipy` | independent numerical cross-checks |
| `dev` | pytest, ruff, mypy, hypothesis | development |

### Environment variables

| Variable | Effect |
| :--- | :--- |
| `NO_COLOR` | disable coloured output entirely |
| `FORCE_COLOR` | force colour even when not a TTY |
| `HF_HUB_OFFLINE=1` | hard offline mode for Transformers |
| `OMP_NUM_THREADS` | pin CPU thread count (recorded in every benchmark) |

The engine itself needs **no** environment variables and reads no config from `$HOME`.

---

## 9. Usage

### 9.1 CLI — the 5-minute tour

```bash
# 0. What can this machine do? (never fails on missing features)
tensorcompact doctor

# 1. What is inside this model? (read-only)
tensorcompact inspect --model ./models/qwen2.5-0.5b

# 2. Which layers tolerate compression? (needs a local calibration file)
tensorcompact profile \
  --model ./models/qwen2.5-0.5b \
  --calib ./data/calibration.jsonl \
  --ranks 4,8,16,32 \
  --out ./reports/sensitivity.json

# 3. Turn measurements into a plan (deterministic, hashed)
tensorcompact plan \
  --sensitivity ./reports/sensitivity.json \
  --target-reduction 0.5 \
  --objective balanced \
  --out ./plans/compression.yaml

# 4. See what would happen, without writing anything
tensorcompact compress \
  --model ./models/qwen2.5-0.5b \
  --plan ./plans/compression.yaml \
  --out ./models/qwen-mpo \
  --dry-run

# 5. Do it
tensorcompact compress \
  --model ./models/qwen2.5-0.5b \
  --plan ./plans/compression.yaml \
  --out ./models/qwen-mpo

# 6. Recover lost quality (SFT or logit distillation)
tensorcompact heal \
  --model ./models/qwen-mpo \
  --teacher ./models/qwen2.5-0.5b \
  --data ./data/healing.jsonl \
  --mode logit --steps 200 \
  --out ./models/qwen-healed

# 7. Quantize the dense layers that stayed dense (cores are left alone)
tensorcompact quantize \
  --model ./models/qwen-healed \
  --precision int8 \
  --out ./models/qwen-final

# 8. Verify, evaluate, benchmark
tensorcompact verify  --model ./models/qwen-final
tensorcompact evaluate --model ./models/qwen-final --dataset ./data/eval.jsonl
tensorcompact bench   --original ./models/qwen2.5-0.5b \
                      --compressed ./models/qwen-final \
                      --out ./reports/final

# 9. Serve locally (loopback only by default)
tensorcompact serve --model ./models/qwen-final \
                   --base-model ./models/qwen2.5-0.5b \
                   --port 8765
```

Global options available on every command:
`--seed`, `--offline/--online`, `--log-level`, `--log-format {text,json}`, `--workdir`, `--debug`,
`--non-interactive`.

**Exit codes** (stable, scriptable):

| Code | Meaning |
| ---: | :--- |
| `0` | success |
| `2` | usage / bad input |
| `3` | integrity failure (tampering, unsafe path) |
| `4` | infeasible (budget, memory, constraints) |
| `5` | unsupported / unavailable backend or architecture |
| `6` | numerical failure (NaN, singular covariance) |
| `130` | interrupted — a resume command is printed |

### 9.2 Python API — compress one layer

```python
import torch
from tensorcompact.math.shape_optimizer import search
from tensorcompact.math.svd_decomposer import tt_svd, RankSpec

W = torch.randn(4096, 4096)                     # your layer weight

# 1. Choose a tensorisation (enumerates d=2,3,4 and scores them)
cand = search(4096, 4096, orders=(2, 3, 4), max_rank=32).selected
print(cand.order, cand.shape.out_factors, cand.shape.in_factors, f"{cand.param_reduction:.1%}")

# 2. Decompose
result = tt_svd(W, cand.shape, RankSpec(policy="energy", energy=0.99, max_rank=32))
print(result.ranks, result.relative_error, result.params)

# 3. Wrap it as a drop-in nn.Module (never materialises the dense weight)
from tensorcompact.math.mpo_linear import MPOLinear
layer = MPOLinear(result.cores, cand.shape)
y = layer(torch.randn(8, 4096))                 # (8, 4096)
```

### 9.3 Python API — full model

```python
from pathlib import Path
from tensorcompact.optimizer.plan import load_plan
from tensorcompact.surgeon.model_surgeon import compress_model
from tensorcompact.integrations.transformers_adapter import load_local_model

model, tokenizer, config = load_local_model(Path("./models/qwen2.5-0.5b"))
plan = load_plan(Path("./plans/compression.yaml"))

result = compress_model(model, plan, Path("./models/qwen-mpo"), config=config)
print(result.to_json()["parameter_reduction"])
```

### 9.4 Activation-aware (weighted) compression

```python
import torch
from tensorcompact.math.activation_aware import activation_aware_mpo
from tensorcompact.math.covariance import CovarianceAccumulator

acc = CovarianceAccumulator(dim=4096)
for batch in calibration_batches:          # x shape (..., 4096)
    acc.update(batch)
H = acc.finalize()                          # E[xxᵀ]

result = activation_aware_mpo(
    W, H, cand.shape, RankSpec(policy="fixed", max_rank=32), variant="retensorize"
)
print(result.weighted_relative_error, result.details["plain_weighted_error"])
print(result.weighted_error_regret)         # how far from the matrix-optimal solution
```

---

## 10. Measured results

**Hardware:** 8 logical cores (x86_64), 15.4 GiB RAM, **no GPU**, Python 3.12.16, torch 2.15.0+cpu,
Linux 7.1.5. All numbers produced by this repository; raw data in `reports/phase7/`.

### 10.1 Intra-layer speed and size (batch = 256 tokens, random weights)

See the table in [§4.2](#42-faster-inference--conditional-and-measured). Reproduce with:

```bash
python -m pytest tests/unit/test_benchmarks.py -q -m performance
```

### 10.2 Reconstruction quality vs. rank (spectrum-decaying weights, rank 64, energy 0.99)

| Shape | Order `d` | Bond ranks | Parameter cut | Relative error |
| :--- | :---: | :--- | ---: | ---: |
| 512 × 512 | 2 | `[1, 16, 1]` | 93.8% | 60.9% |
| 1024 × 1024 | 2 | `[1, 16, 1]` | 96.9% | 62.3% |

The energy policy asked for 99% retained energy but the `max_rank=16` cap bound first, so the achieved
error is high — exactly the behaviour the spec requires to be *reported* rather than hidden. Raising the
cap to the true rank (64) drives the error to ~0. This is the trade-off curve the profiler exists to
measure per layer.

### 10.3 End-to-end on a tiny local model (2 layers, 21 760 parameters)

| Metric | Value |
| :--- | ---: |
| Parameters before → after | 21 760 → 5 440 (**−75.0%**) |
| MPO layers replaced | 14 of 14 projections |
| Artifact size on disk | 17 864 bytes |
| Perplexity before → after | 64.23 → 63.84 |
| Relative perplexity delta | −0.61% |

> The perplexity delta is **not evidence of quality preservation**: the fixture model is randomly
> initialised and scored on random tokens, so it measures plumbing, not language modelling. It confirms
> the artifact loads, layers are swapped and inference runs. Real quality evaluation requires a real
> checkpoint and is gated behind `tensorcompact bench`.

### 10.4 Memory accounting (re-verified 2026-12-02)

| Measurement | Value | Bound / tolerance |
| :--- | ---: | :--- |
| Peak live tensor bytes, `4096×4096` fp32, `d=3` TT-SVD | 269 549 608 B (**4.02× dense**) | ≤ `8 × dense_bytes` (`AC-038`) |
| Predicted peak RSS (`estimate_resources`) | 409 495 142 B | — |
| Measured peak RSS (fresh process, committed run) | 372 895 744 B | relative error **9.81%** ≤ 25% (`AC-018`) |

The first measurement of `AC-038` produced **9.02×** dense: the error-accounting path materialised
three full fp64 copies (128 MiB each at this size), each sweep step copied the whole tensor to fp64
for its norm, and `crop` copied even when no crop was needed. The fixes accumulate fp64 sums in
row chunks, release the interleaved buffer after the first bond, and make exact-shape `crop` a view.
Reports: `benchmarks/reports/phase1_decomposition_memory.json` and
`benchmarks/reports/memory_prediction.json`. Repeated runs on the same host measured a 0.6–10%
relative error (RSS sampling is not deterministic); every run stayed inside the 25% tolerance. Running
the commands below rewrites both reports with that run's measurement. Reproduce with:

```bash
pytest tests/performance/test_decomposition_memory.py -q -m performance
pytest tests/performance/test_memory_prediction_accuracy.py -q -m performance
```

Environment for these two numbers: Python 3.12.16, torch 2.15.0 (CUDA build, no device exposed),
Linux 7.1.5, CPU-only. Both measurements run in a fresh interpreter through
`scripts/measure_decompose_memory.py`; a second run in the same process reuses freed arenas and
under-reports RSS by ~25%.

---

## 11. Limitations (read this)

1. **No large-model validation.** 7B+ checkpoints (≈28 GB in fp32) do not fit in 15 GiB. The largest
   credible local validation here is ≤ 1B parameters. Any claim about larger models would be fiction.
2. **No GPU validation.** Triton and CUDA backends are capability-gated and marked `[B] BLOCKED`;
   no kernel has been benchmarked on real hardware.
3. **Parameter reduction ≠ latency reduction.** MPO layers can be slower than dense at high ranks or
   large batches. The benchmark reports `mpo_slower_than_dense` explicitly.
4. **Decoder-only models.** Llama, Qwen2, Mistral and Phi adapters exist; encoder-only,
   encoder-decoder, vision and MoE-aware compression are **not** supported.
5. **Quantization is a reference path.** int8/int4/NF4 are correct and validated but dequantize before
   the matmul — they do **not** save memory at runtime. Real kernels are a road map item.
6. **`serve` is a convenience server**, not a production inference API: one endpoint, loopback by
   default, no batching scheduler, no TLS. It performs real greedy generation but requires the local
   `--base-model` the artifact was compressed from (compressed artifacts do not contain embeddings,
   norms or the output head).
7. **Parenthetical documentation gap.** Module and function docstrings are complete at module level;
   per-symbol docstrings are partially missing (tracked in `pyproject.toml`).
8. **Not validated against published results.** We did not reproduce CompactifAI's numbers and do not
   claim to. Different hardware, budget and calibration.

---

## 12. Security & privacy

Local-first by construction:

* **No telemetry, no analytics, no update checks, no cloud calls.** Verified by an import-graph test
  that fails if any HTTP client is imported anywhere in the package.
* **`--offline` installs a process-wide socket guard** that raises `OfflineViolationError` on any
  outbound connection (loopback is still allowed).
* **safetensors only.** Pickle checkpoints are refused with an explanatory error. `torch.load` is
  permitted only with `weights_only=True`, enforced by a CI scanner.
* **`trust_remote_code` is hard-coded to `False`** with no override; models that require it fail
  closed.
* **Artifact jail.** Every path from a manifest is resolved and asserted to stay inside the artifact
  root, after symlink resolution.
* **SHA-256 per tensor file**, verified on every load — including artifacts you just produced.
* **Atomic writes.** A crash leaves the previous artifact untouched; no half-valid model.
* **`serve` binds `127.0.0.1`** and refuses a non-loopback address unless you pass both
  `--allow-remote` and a bearer `--token`.

**What integrity does *not* give you:** a valid, checksummed safetensors file can still contain a
malicious or degraded model. This engine guarantees *artifact integrity and loader safety*, not the
semantic trustworthiness of the weights.

Full threat model: [`.factory/SECURITY_AUDIT.md`](.factory/SECURITY_AUDIT.md).

---

## 13. Project layout

```
TensorCompact-Engine/
├── .factory/                     # contracts: SPEC, ARCHITECTURE, TASKS, AGENTS, SECURITY_AUDIT
├── docs/
│   ├── research/                 # CompactifAI, TT-SVD/MPO, activation-aware, quantization
│   ├── mathematical-foundations/  # derivations & proofs
│   ├── architecture/             # determinism, memory model
│   ├── benchmarking/             # measurement protocol, numerical audit
│   └── decisions/                # ADR-001 … ADR-009
├── src/tensorcompact/
│   ├── core/                     # config, errors, types, io, logging, render, provenance
│   ├── math/                     # tensorize, shape_optimizer, svd_decomposer, mpo_linear, …
│   │   └── decomposers/          # exact/truncated/randomized/iterative/low-rank/tt/act-aware
│   ├── hardware/                 # detection, capabilities, memory estimation
│   ├── profiler/                 # hooks, calibration, sensitivity, evaluation
│   ├── optimizer/                # cost model, allocator, Pareto, plan
│   ├── surgeon/                  # adapters, inspector, replacement, streaming
│   ├── serialization/            # manifest, integrity, loader/serializer, migrations
│   ├── healing/                  # distillation, teacher cache, checkpoints, healer
│   ├── quantizer/                # affine/NF4 reference paths, policy
│   ├── runtime/                  # execution, generation, KV cache, serving
│   ├── experiments/              # run tracking, comparison
│   ├── benchmarks/               # harness, statistics, quality, reports
│   ├── integrations/             # transformers adapter (offline), datasets, tokenizer
│   └── security/                 # offline guard, validators, redaction
├── tests/                        # 289 tests: unit · numerical · integration · performance · security
├── reports/phase7/               # raw measurement JSON
└── scripts/                      # validate_contracts.py, check_forbidden_apis.py, scan_secrets.sh
```

---

## 14. Development

```bash
# Format, lint, types, tests
ruff format --check .
ruff check .
mypy                       # strict, 134 checked files
pytest -q -m "not gpu and not slow"

# Contract integrity (the specification is executable)
python scripts/validate_contracts.py
python scripts/build_acceptance_matrix.py --check   # non-zero until AC anchors are fixed

# Security scanners
python scripts/check_forbidden_apis.py
bash scripts/scan_secrets.sh
```

The project is **spec-driven**: `.factory/SPEC.md` defines 144 acceptance criteria, each owned by an
atomic task in `.factory/TASKS.md` and anchored to an executable test. `scripts/validate_contracts.py`
fails if an AC loses its owner or its test. Current state: **89/96 tasks verified (3 blocked: GPU + real-model assets; 2 pending, 1 in progress, 1 deferred), 289 tests passing**.

Evidence over assertion:

* an AC that cannot be executed is `[B] BLOCKED`, never `[x]` done;
* a benchmark that was not run is not reported;
* a capability that was not probed is reported as unknown, not as present.

---

## 15. Citation & license

Apache-2.0 — see [LICENSE](LICENSE).

If you use this work, cite the design contracts and the underlying literature:

```bibtex
@software{tensorcompact_engine,
  title  = {TensorCompact-Engine: adaptive MPO tensor-network compression for LLMs},
  year   = {2026},
  url    = {https://github.com/murdok1982/TensorCompact-Engine},
  note   = {Research preview; see .factory/SPEC.md for the normative specification}
}
```

Key references: Oseledets (2011) *Tensor-Train Decomposition*; Tomut et al. (2024) *CompactifAI*;
Yuan et al. (2024) *ASVD*; Dettmers et al. (2023) *QLoRA*; Halko et al. (2011) *Randomized SVD*.

---

*TensorCompact-Engine v0.1.0 — built spec-first, measured honestly, and still a research preview.*
