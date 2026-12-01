# Research Note — Quantization and Local Runtime

- **Sources:** GPTQ (Frantar et al., 2022), AWQ (Lin et al., 2023), QLoRA/NF4 (Dettmers et al., 2023), bitsandbytes docs, PyTorch 2.x `torch.compile` / SDPA / `torch.library` docs, Triton language docs.
- **Status:** literature + capability note. Normative policy is `SPEC §6.10`; capability enforcement is `ARCHITECTURE.md §10`.

---

## 1. Quantization families relevant to this project

| Scheme | Formula | Strengths | Constraints |
| :--- | :--- | :--- | :--- |
| Symmetric per-tensor int8 | `s = max|w| / 127`, `q = clamp(round(w/s), -127, 127)` | Simplest, hardware-friendly | Outlier-sensitive |
| Group-wise affine int8/int4 | per group `g`: `s = (max-min)/(2^b-1)`, `z = -round(min/s)` | Robust to outliers, cheap metadata | Needs dequant in the kernel |
| NF4 (QLoRA) | 16 normal-quantile levels, block absmax (64) | Strong at 4-bit for weights | Non-uniform; needs a codebook LUT |
| GPTQ / AWQ | error-compensated / activation-aware scaling | Best 4-bit quality | Require calibration and a real kernel; out of scope for v1.0 |

**Scope decision.** v1.0 implements group-wise affine int8/int4/NF4 as a **reference path** plus optional bitsandbytes kernels. GPTQ/AWQ are *not* implemented; claiming them would be false. They are listed as future work.

## 2. Why "reference path" must be labelled

A pure-PyTorch `quantize → dequantize → matmul` loop:

- does **not** save memory in practice (it materialises the dequantized weight),
- is slower than fp16,
- exists to *validate* the numerics and the metadata, not to accelerate.

Presenting it as an INT4 inference kernel would violate `SPEC §17`. The result object therefore carries `reference_fallback: bool` (`AC-133`).

## 3. Interaction with MPO cores

MPO cores are small and numerous. Quantizing them:

- adds per-core scale metadata that can exceed the core itself at low bond dimensions,
- breaks the error accounting of the decomposition (quantization error is no longer the only error),
- is not supported by any known kernel for contraction.

Default: **cores are excluded from quantization** (`AC-132`). The policy engine may enable it explicitly, and then the *measured* combined error is reported.

## 4. Runtime considerations (PyTorch 2.x)

| Capability | Status in our design | Notes |
| :--- | :--- | :--- |
| `torch.compile` | Optional backend, smoke-gated (≤ 120 s) | Compilation can be slower than eager for small/odd shapes; must be measured, not assumed |
| Triton | Optional, CUDA-only | Not available on CPU; the backend reports `unavailable` with a reason |
| bf16 | Requires Ampere+ on GPU; emulated/slow on old CPUs | Probe, don't assume |
| SDPA | Used by Transformers for attention | We must not break the attention implementation when replacing projections (`AC-106`) |
| CUDA graphs | Not used in v1.0 | Incompatible with dynamic shapes and some allocators |
| Determinism | `torch.use_deterministic_algorithms` where supported | Some CUDA kernels remain nondeterministic; documented in `docs/architecture/determinism.md` |

## 5. KV cache

Analytic size for a decoder with `L` layers, `H_kv` KV heads, head dim `D`, sequence `S`, batch `B`, `dtype_bytes`:

```
bytes = 2 · L · H_kv · D · S · B · dtype_bytes
```

(The factor 2 is K and V.) For a 0.5B model with `L=24, H_kv=2, D=64, S=2048, B=1, bf16` this is `2·24·2·64·2048·2 ≈ 50 MiB` — small compared to weights, but it dominates long-context batch serving. **It is reported separately from model size** (`AC-142`); conflating them is the most common dishonest compression metric.

## 6. What we refuse to claim

- That 4-bit quantization of an MPO-compressed model preserves quality without measurement.
- That compiling makes inference faster on every shape.
- That a pure-Torch quantizer saves memory.
- That CPU inference of a compressed model is faster than dense — measured, and often false.

## 7. References

- Frantar et al., *GPTQ*, arXiv:2210.17323; Lin et al., *AWQ*, arXiv:2306.00978; Dettmers et al., *QLoRA*, arXiv:2305.14314.
- bitsandbytes documentation (8-bit/NF4 kernels).
- PyTorch `torch.compile` and Triton documentation (version-specific behaviour must be re-verified per pinned version).
