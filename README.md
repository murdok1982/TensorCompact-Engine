# TensorCompact-Engine

**Adaptive tensor-network compression, quality recovery and local inference for Large Language Models.**

> **Project status: PHASE 0 — CONTRACTS ONLY.**
> There is **no implementation yet**. This repository currently contains the specification, architecture,
> backlog, agent protocol, threat model and cross-contract validation for the framework described below.
> Every command shown in this README is a **planned interface**, not a working feature. Nothing here has
> been benchmarked, because nothing here runs. See [Project status](#project-status) for the exact truth.

---

## What this framework is meant to be

A sovereign, local-first Python framework that takes a decoder-only LLM checkpoint, decides **per layer**
whether and how to compress it, and produces a smaller model with **measured** quality, memory and latency
trade-offs. The pipeline is:

```
inspect → profile sensitivity → plan → compress (MPO/TT) → heal (distill) → quantize → evaluate → serve
```

Distinctive design commitments (all normative in [`.factory/SPEC.md`](.factory/SPEC.md)):

- **Matrix Product Operator (MPO) weight representation** via sequential TT-SVD, with rank policies
  (`fixed`, `energy`, `tolerance`, `budget`) and configurable canonical forms.
- **Activation-aware weighted decomposition** with a triangular-solve unwhitening path — and an explicit
  statement that this is **exactly optimal only for matrix ranks**, never for tensor ranks.
- **No dense weight reconstruction** on the inference path.
- **Four independent metrics.** Parameter reduction, serialized size, runtime memory and latency are
  never conflated into a single "compression %".
- **Honest performance reporting.** If the compressed model is slower, the report says so.
- **Fail-closed loading.** safetensors + JSON manifest + SHA-256; pickle is refused; no remote code.
- **Fully offline.** No telemetry, no cloud, no implicit network access.

---

## Project status

| Phase | Scope | State |
| :--- | :--- | :--- |
| **0** | Contracts, architecture, backlog, threat model, CI design | **Complete** — 10/10 tasks verified |
| 1 | Tensor mathematics (tensorize, shape optimiser, TT-SVD, activation-aware) | Not started |
| 2 | `MPOLinear` + contraction engine | Not started |
| 3 | Hardware profiling, sensitivity, optimiser | Not started |
| 4 | Model surgeon + serialization | Not started |
| 5 | Healing + hybrid quantization | Not started |
| 6 | Runtime + CLI + experiments + benchmarks | Not started |
| 7 | Final audit + release | Not started |

Progress is tracked mechanically in [`.factory/TASKS.md`](.factory/TASKS.md) (10 / 84 tasks verified) and
cross-checked by `scripts/validate_contracts.py`.

### What is *not* available

- No Python API. `import tensorcompact` exposes only a version string.
- No CLI. The `tensorcompact` entry point is declared in `pyproject.toml` but resolves to a module that
  does not exist yet (`TASK-P6-009`).
- No benchmarks, no trained artifacts, no compatibility claims for any model family.

Any README, blog post or paper claiming results from this repository before Phase 7 is mistaken.

---

## Requirements

| Component | Requirement | Notes |
| :--- | :--- | :--- |
| Python | **3.11 or 3.12** | `requires-python = ">=3.11,<3.13"`. Python 3.14 is not supported. |
| PyTorch | `>=2.9,<3` | CPU is sufficient for the mathematical pipeline. CUDA optional. |
| OS | Linux x86_64 | Other POSIX platforms are best-effort and untested. |
| GPU | Optional | Triton / bf16 / bitsandbytes require a CUDA device (compute capability ≥ 7.0 / ≥ 8.0). |

---

## Development setup (contracts only, today)

```bash
git clone <repo> && cd TensorCompact-Engine

# 3.12 is available through uv on this machine; pick whichever you have.
uv venv --python 3.12 .venv
source .venv/bin/activate

pip install -e ".[dev]"      # once Phase 1 lands, this installs a working package

python scripts/validate_contracts.py    # cross-contract integrity gate (works today, no deps)
```

The validator is dependency-free (standard library only) so it can gate CI before any package exists.

### Quality gates (defined now, meaningful from Phase 1)

```bash
ruff format --check .
ruff check .
mypy
pytest -q -m "not gpu and not slow"
pytest -q tests/security
pip-audit
```

---

## Planned CLI surface (Phase 6 — not implemented)

The full contract is [`SPEC.md §7.6`](.factory/SPEC.md). Intended workflow:

```bash
tensorcompact doctor                      # hardware + backend capabilities (with reasons)
tensorcompact inspect  --model ./models/qwen-local
tensorcompact profile  --model ./models/qwen-local --calib ./data/calibration.jsonl --out ./reports/sensitivity.json
tensorcompact plan     --sensitivity ./reports/sensitivity.json --target-reduction 0.60 --objective balanced --out ./plans/compression.yaml
tensorcompact compress --model ./models/qwen-local --plan ./plans/compression.yaml --out ./models/qwen-mpo
tensorcompact heal     --model ./models/qwen-mpo --teacher ./models/qwen-local --data ./data/healing.jsonl --out ./models/qwen-healed
tensorcompact quantize --model ./models/qwen-healed --policy ./configs/quant.yaml --out ./models/qwen-final
tensorcompact evaluate --model ./models/qwen-final --dataset ./data/eval.jsonl
tensorcompact bench    --original ./models/qwen-local --compressed ./models/qwen-final --out ./reports/final
tensorcompact verify   --model ./models/qwen-final
tensorcompact serve    --model ./models/qwen-final        # 127.0.0.1 only by default
```

Global options on every command: `--config`, `--seed`, `--offline/--online`, `--log-level`,
`--log-format {text,json}`, `--workdir`, `--debug`, `--non-interactive`.

Exit codes are part of the contract: `0` ok · `2` usage · `3` integrity · `4` infeasible ·
`5` unsupported/unavailable · `6` numerical · `130` interrupted.

---

## Offline guarantees

- No telemetry, no analytics, no update checks, no remote logging.
- `--offline` (default for long jobs) installs a process-wide socket guard that raises
  `OfflineViolationError` on any connection attempt.
- Model and dataset files must exist locally. Nothing is downloaded automatically.
- First-time installation requires network access to fetch dependencies; after that the tool runs
  disconnected. *Installing* offline is only possible with a pre-populated wheel cache, and the README
  will say so explicitly rather than pretending otherwise.

---

## Security posture

| Control | Status |
| :--- | :--- |
| safetensors-only artifacts, pickle refused | Contracted (`ADR-006`, `AC-114`) |
| `trust_remote_code=False`, hard-coded | Contracted (`AC-117`) |
| Artifact-path jail (traversal / symlink escape) | Contracted (`AC-113`, `AC-182`) |
| SHA-256 integrity on every load | Contracted (`AC-112`) |
| `yaml.safe_load` only | Contracted (`AC-181`) |
| Forbidden-API CI scan (`pickle`, unsafe `torch.load`) | Contracted (`AC-186`) |
| Threat model + findings log | [`.factory/SECURITY_AUDIT.md`](.factory/SECURITY_AUDIT.md) |

**What integrity checking does not give you:** a valid, checksummed safetensors file can still contain a
malicious or degraded model. This framework guarantees *artifact integrity and loader safety*, not the
*semantic trustworthiness* of the weights.

---

## Repository map

```
.factory/           SPEC · ARCHITECTURE · TASKS · AGENTS · SECURITY_AUDIT · CONTRACT_VALIDATION
docs/research/      Literature notes (CompactifAI, TT-SVD/MPO, activation-aware, quantization)
docs/mathematical-foundations/   Derivations: tensor conventions, error identity, weighted SVD, padding
docs/architecture/  Determinism policy, memory model
docs/benchmarking/  Measurement protocol
docs/decisions/     ADR-001 … ADR-008
src/tensorcompact/  Package skeleton (empty modules — Phase 1 onward)
tests/              unit · numerical · integration · performance · security · fixtures
scripts/            validate_contracts.py (runs today)
```

---

## Known limitations (current and structural)

1. **No implementation.** Everything above Phase 0 is a plan.
2. **No GPU validation on the development host.** No CUDA device is present, so Triton/CUDA acceptance
   criteria remain blocked (`[B]`) rather than claimed.
3. **Real-model validation is bounded.** With 15 GiB RAM and no GPU, the largest credible local validation
   is a ≤ 1B parameter model in fp32/bf16. 7B+ compression is out of reach here and will not be claimed.
4. **Parameter reduction ≠ speed.** MPO layers can be slower than dense matmuls; the framework reports
   this rather than hiding it.
5. **Decoder-only architectures.** Encoder, encoder-decoder, vision and MoE-aware compression are out of
   scope for v1.0.
6. **No quantization kernels of our own.** int8/int4/NF4 are reference implementations plus optional
   bitsandbytes backends, labelled as such.

---

## Contributing

Read [`.factory/AGENTS.md`](.factory/AGENTS.md) first. The short version:

- No code before its contract exists.
- Every completed task needs a command, an exit code and captured output.
- An acceptance criterion that cannot be executed is `[B]` blocked, never `[x]` done.
- Never claim a speedup, a compression ratio or a quality result that was not measured.

`CONTRIBUTING.md`, `CHANGELOG.md` and `SECURITY.md` are scheduled for Phase 7 (`TASK-P7-005`).

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

## Citation

`CITATION.cff` is scheduled for Phase 7. Until then, cite the contracts in `.factory/` if you must
reference the design, and do not cite results (there are none).
