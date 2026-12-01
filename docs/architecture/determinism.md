# Determinism Policy and Its Limits

Companion to `SPEC.md §6.14`. Reproducibility is a scientific requirement, but "bit-identical" is a claim with preconditions. This document states exactly what is promised.

---

## 1. What is promised

| Claim | Scope | Verified by |
| :--- | :--- | :--- |
| Same input + same seed ⇒ identical cores (CPU, fp32/fp64) | same host, same library versions | `AC-037` |
| Same config + same seed ⇒ byte-identical `compression_plan.yaml` | same host | `AC-090` |
| Same config + same seed ⇒ identical metric JSON (excluding timings) | same host, same library versions | `AC-151` |
| Checkpoint resume reproduces the next-step loss | same host | `AC-125` |

## 2. What is **not** promised

| Non-promise | Reason | Mitigation |
| :--- | :--- | :--- |
| Bit-identical GPU results | CUDA reduction order, cuBLAS heuristics, atomics | report device + versions; tolerance-based tests (`1e-5`) |
| Bit-identical across PyTorch versions | SVD/LAPACK/oneDNN changes | environment fingerprint recorded in every run (`AC-154`) |
| Bit-identical across CPU core counts | threaded reductions change summation order | record `OMP_NUM_THREADS`, `torch.get_num_threads()` |
| Bit-identical with TF32 enabled | reduced mantissa | TF32 disabled in all numerical tests, state recorded |
| Determinism under `torch.compile` | fusion/reordering changes rounding | compile backend tested by tolerance, not equality |

## 3. Mechanism

1. **One master seed** per run, recorded. Derived seeds are produced by a **counter-based** split (e.g. `seed_for("shuffle") = blake2b(f"{master}:shuffle")`), not by consuming a global RNG, so adding a new consumer does not shift every other stream.
2. `torch.manual_seed(master)` and `numpy.random.default_rng(derived)` are set explicitly at run start.
3. Dataloader shuffling uses a `torch.Generator` seeded from the derived stream — never the global RNG.
4. `torch.use_deterministic_algorithms(True, warn_only=False)` where supported; failures surface as `NumericalError` rather than silently degrading.
5. `torch.backends.cudnn.benchmark = False` (avoids autotuner nondeterminism) for reproducibility profiles.
6. TF32 explicitly disabled: `torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`.
7. Thread count recorded; CPU benchmarks run with a fixed `torch.set_num_threads` value so latency numbers are comparable.

## 4. Known nondeterministic operations (inventory)

To be extended as code lands. Any addition must be justified and reflected in test tolerances.

| Operation | Why | Where used |
| :--- | :--- | :--- |
| `torch.linalg.svd` on CUDA | cusolver algorithm selection | decomposition (GPU path) |
| `scatter_add` / `index_add` on CUDA | atomic accumulation order | not used in v1.0 |
| CUDA `eigh` | similar to SVD | covariance fallback |
| `torch.compile` fused kernels | reassociation | optional backend |
| Multi-threaded `einsum` on CPU | reduction order | contraction (documented tolerance) |

## 5. Reproduction record (per run)

```
seed, python, torch, numpy, cuda, cudnn, device_name, device_capability,
dtype, tf32_flags, torch_num_threads, omp_num_threads, os, kernel,
source_model_hash, dataset_hashes[], config_sha256, git_commit
```

This is written to `environment.json` in every run directory (`AC-150`, `AC-154`). A run without a fingerprint is invalid and the resume guard will refuse it (`AC-152`).

## 6. Consequences for benchmarking

Because thread count and allocator state affect latency, the benchmark harness:

- fixes thread count and records it,
- performs warmup before measurement,
- synchronises CUDA before timestamps,
- resets peak-memory counters,
- stores raw samples so statistics can be recomputed.

See `docs/benchmarking/protocol.md`.
