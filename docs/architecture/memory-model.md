# Memory Model & Streaming Strategy

Companion to `SPEC.md §6.9`, `ARCHITECTURE.md §9.2`. Compression of a model that does not fit in RAM is the normal case, not the exception, so the memory model is a first-class design object.

---

## 1. Budget decomposition

For a layer `W ∈ ℝ^{M×N}` at dtype `b` bytes/element:

| Item | Formula | Notes |
| :--- | :--- | :--- |
| Source weight | `M·N·b` | must be resident (or memory-mapped) |
| Padded copy | `M'·N'·b` | only if padding is needed |
| Interleaved copy | `M'·N'·b` | **unavoidable** (`ADR-002`), peak co-resident with the padded copy |
| SVD workspace | `≈ c_svd · min(P, Q) · max(P, Q) · b`, `P = r_{k-1}p_k`, `Q = ∏_{j>k}p_j` | backend constant, measured |
| Residual tensor | `≤ M'N'·b` | shrinks with each site |
| Output cores | `Σ_k r_{k-1}m_kn_kr_k · b` | final artifact size |
| Activations (calibration) | `B·T·N·b` per hooked layer, or `N·N·b` for covariance | streamed, not stored per token |

`est_peak ≈ source + padded + interleaved + max_k(SVD_k + residual_k) + cores + accumulator`.

**Measured calibration.** `c_svd` and the residual overlap are measured per backend/dtype (`TASK-P3-002`), and the report labels any constant that is still an estimate (`estimated=true`). No magic numbers.

## 2. Streaming strategy

Default mode processes **one block at a time**, and within a block **one layer at a time**:

```
for block in model.blocks:
    load block to compute device (if it fits)
    for layer in block.eligible_layers:
        W = layer.weight                      # resident
        float32 copy for decomposition        # if needed
        shape = optimize_tensorization(M, N)
        cores = decompose(W, shape)
        replace layer; free intermediates
    offload block; empty caches
```

Guarantees:

- At most one block's weights plus one layer's workspace are live.
- The source model is never fully materialised in a new process (memory-mapped loading where the format allows).
- `torch.cuda.empty_cache()` is called **only** between blocks.

## 3. Chunked contraction (runtime)

Forward pass working set at site `k` is `B·(∏_{j≤k}m_j)·r_k` elements. Given `budget.temp_bytes`, the engine computes the largest `chunk` such that

```
chunk · max_k[(∏_{j≤k} m_j) · r_k] · b ≤ budget.temp_bytes
```

and processes `B` in `ceil(B/chunk)` passes. This trades a small loop overhead for a hard memory bound. The chosen chunk size is recorded so that latency can be attributed correctly.

## 4. Pre-flight refusal

Before any decomposition, `assert_resources_available(est, safety_factor ≥ 1.15)` compares `est_peak` against **available** (not total) RAM and VRAM and against free disk for the artifact. Refusal is a typed error naming:

- the binding resource,
- required bytes,
- available bytes,
- the deficit,
- a remediation hint (e.g. `--block-budget 4GiB`, or use a smaller model).

Starting a job that is known to fail is a contract violation.

## 5. Failure semantics

| Failure | Handling |
| :--- | :--- |
| Pre-flight says no | `InsufficientResourcesError`, nothing allocated |
| Allocation fails despite pre-flight | catch `torch.OutOfMemoryError` → `MemoryBudgetExceededError` with estimated vs requested; release blocks; abort cleanly |
| Disk full during save | artifact temp dir removed, `status="failed"` recorded, source untouched |
| Process killed | temp dir left with `incomplete` marker; resume can restart from the last completed block |

## 6. What the numbers do **not** mean

- Lower peak RAM during compression ≠ lower inference memory.
- Smaller artifact ≠ smaller runtime footprint (KV cache and activations are independent).
- `est_peak` is a **prediction**; the reported measurement is authoritative (`AC-018` records the error).

## 7. Development-host reality check

This host: 8 logical cores, ~15 GiB RAM, no GPU, 417 GiB free disk.

- `4096×4096` fp32 layer: 64 MiB source; peak during `d=3` decomposition well under 1 GiB. Fine.
- Qwen2.5-0.5B fp32: ~2 GiB weights; streaming compression is feasible within ~6–8 GiB.
- 7B fp32: ~28 GiB — **infeasible**. The framework must refuse it with a clear message rather than OOM halfway.
