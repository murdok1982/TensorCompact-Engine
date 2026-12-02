# Benchmark Protocol

Normative for `SPEC.md §3 F-18`. Any number that appears in a report must have been produced by this protocol.

---

## 1. Principles

1. **Nothing is reported that was not measured.** No extrapolation, no "expected" values, no results copied from papers.
2. **Four metrics stay separate**: parameter count, serialized bytes, runtime memory, latency. A single "compression %" is a reporting defect (`AC-163`).
3. **Unfavourable results are published.** If the compressed model is slower, the report says so (`AC-076`).
4. **Raw samples are retained** so statistics can be recomputed and audited (`AC-165`).

## 2. Measurement procedure

### 2.1 Latency

```
set thread count (record it)
warmup: 3 iterations (discarded)
measure: 5–20 iterations
synchronise device before each timestamp (CUDA)
record every sample
report: n, median, p90, std, min, max
```

- Prefill and decode are measured **separately** (`AC-141`).
- Decode is reported per token and includes KV-cache update cost.
- Memory measurements reset peak counters (`torch.cuda.reset_peak_memory_stats()`) before the run and collect after.

### 2.2 Memory

| Metric | Method |
| :--- | :--- |
| Peak VRAM | `torch.cuda.max_memory_allocated()` (+ `reserved` reported separately) |
| Peak RSS | `psutil.Process().memory_info().rss` sampled at a fixed interval + peak tracker |
| Peak CPU tensor bytes | profiler allocator timeline folded into a live-bytes curve (no CUDA counter on CPU) |
| Weights bytes | `sum(t.numel()*t.element_size())` over model parameters |
| KV cache bytes | analytic formula + measured delta across a generation |

KV cache is never folded into "model size" (`AC-142`).

On a CPU-only host the CUDA peak counter does not exist. The implementation lives in
`hardware/memory_measurement.py`: tensor peaks come from the profiler's allocation timeline and RSS
peaks from a background sampler. Measurements that feed `AC-018`/`AC-038` run in a **fresh process**
(`scripts/measure_decompose_memory.py`) because glibc keeps non-main arenas resident; a second run in
the same interpreter reuses those pages and under-reports by roughly 25%. Reports are stored in
`benchmarks/reports/phase1_decomposition_memory.json` and `benchmarks/reports/memory_prediction.json`.

### 2.3 Quality

- Perplexity: token-weighted over the whole corpus, fixed tokenisation, fixed max length; formula in `SPEC §6.12`.
- KL: teacher vs student on the same token positions, nats, clamped at `1e-12`.
- Both original and compressed models are evaluated with **identical** tokenisation and batching.

### 2.4 Size

| Metric | Definition |
| :--- | :--- |
| Parameters | element count of stored tensors |
| Disk bytes | sum of artifact file sizes (safetensors + manifest) |
| Compression ratio | source params / compressed params |
| Serialized reduction | 1 − compressed bytes / source bytes |

## 3. Comparability rules

A comparison is **valid** only if:

- identical hardware fingerprint (else `--allow-cross-hardware` and an explicit warning),
- identical dtype policy for the compared runs,
- identical thread count,
- identical prompt/dataset hashes,
- identical generation parameters (temperature, top-p, max tokens),
- identical library versions (or a recorded diff).

`AC-165` enforces the hardware guard.

## 4. Report contract

`benchmark_report.md` must contain:

```
## Environment         (hardware, versions, seed, thread count)
## Methodology         (mandatory heading)
## Size                (params, bytes, both reductions)
## Quality             (PPL, KL, per-dataset break-down)
## Latency             (prefill ms, decode ms/token, throughput)
## Memory              (weights, KV cache, peak VRAM/RAM)
## Comparison          (deltas, with sign)
## Limitations         (mandatory heading)
```

`benchmark_results.json` mirrors it with `schema_version` and `raw_samples`.

## 5. Anti-patterns (fail the review)

- Reporting only the best of N runs.
- Changing dtype between original and compressed without saying so.
- Quoting a paper's numbers as our result.
- Reporting throughput that excludes model load but includes it elsewhere.
- Comparing a compressed model's latency measured on GPU with a dense model on CPU.
- Omitting the KV cache when discussing memory savings.
- Claiming "2× faster" from a single un-warmed iteration.

## 6. Recording

Each benchmark run writes:

```
runs/<run_id>/
  config.yaml
  environment.json
  metrics.json
  artifacts.sha256
reports/<name>/
  benchmark_report.md
  benchmark_results.json
```

The final report (`reports/FINAL_REPORT.md`, `TASK-P7-008`) cites run ids for every number.
