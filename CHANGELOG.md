# Changelog

All notable changes to TensorCompact-Engine are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versioning: [SemVer](https://semver.org/).

## [Unreleased] — 2026-12-02

Closes the three pending atomic tasks from the 0.1.0 backlog (82/84 verified; the remaining two are
GPU-gated and stay `[B] BLOCKED`).

### Added

- **Peak-memory measurement harness** (`hardware/memory_measurement.py`): tensor-allocation peak from
  the profiler timeline plus a background RSS sampler, both reporting `available=False` instead of
  guessing when the instrument is missing. `scripts/measure_decompose_memory.py` runs one measured
  TT-SVD scenario in a fresh process.
- **Recorded memory evidence**: `benchmarks/reports/phase1_decomposition_memory.json` (`AC-038`) and
  `benchmarks/reports/memory_prediction.json` (`AC-018`). `4096×4096`, `d=3`, fp32: peak tensor bytes
  4.02× dense against the documented 8× bound; predicted vs measured peak RSS differ by 0.57%.
- **Quantized artifact round-trip** (`AC-134`): `LayerRecord.kind="quantized"` and a `QuantRecord`
  carrying bits, scheme, group size, backend, fallback flag and SHA-256 digests of the scale and
  zero-point buffers. The loader revalidates all of them against the stored tensors.
- `tensorcompact quantize --out` now writes a loadable artifact (previously the option was accepted
  but ignored).

### Fixed

- **Decomposition peak memory**: the error-accounting path materialised three full fp64 copies of the
  weight, each sweep step copied the whole tensor to fp64 for its Frobenius norm, and `crop` copied
  exact-shape matrices. Peak allocation for `4096²` `d=3` dropped from 9.02× to 4.02× dense.
- Quantization tampering now fails closed: a mismatched bit width, group size, scheme, digest,
  backend or a missing record raises `ManifestSchemaError` naming the offending layer.

