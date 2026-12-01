# ADR-006 — safetensors + JSON only; pickle is refused

- **Status:** Accepted (Phase 0)
- **Date:** 2026-12-01
- **Deciders:** `@architect`, AGENT-10
- **Related:** `SECURITY_AUDIT.md §2.1`, `AC-114`, `AC-186`

## Context

Model artifacts are the primary untrusted input (`SECURITY_AUDIT.md §1.3`, boundary B1). PyTorch's default checkpoint format is pickle-based: loading a `.bin`/`.pt` file can execute arbitrary code before any validation is possible. `weights_only=True` mitigates but does not eliminate the risk for exotic payloads, and it cannot validate shapes, dtypes or provenance.

## Decision

1. The compressed artifact format is **safetensors for tensors + JSON for metadata**, with a versioned manifest and per-file SHA-256.
2. The loader refuses pickle-based artifacts with an explicit error explaining the safe alternative. There is no silent fallback and no environment-variable escape hatch in v1.0.
3. `torch.load` is permitted in the tree only with `weights_only=True`, enforced by `scripts/check_forbidden_apis.py` in CI — and even then, only for *reading a user-supplied source checkpoint*, never for the compressed artifact.
4. `pickle`, `dill`, `marshal` imports are banned by Ruff (`banned-api`) as a second, independent control.

## Consequences

**Positive**

- No code execution at load time; memory-mappable; deterministic byte layout.
- Integrity is verifiable per file, which makes tampering detectable.
- Aligns with the ecosystem direction (HF publishes safetensors first).

**Negative**

- Users with legacy `.bin` checkpoints must convert explicitly (documented in README).
- Safetensors cannot store arbitrary Python objects; complex metadata must be JSON-serialisable (intentional).
- Safetensors' header is JSON and must itself be size-limited and validated (covered by `AC-183`).

**Important limitation.** safetensors guarantees *safe parsing*, not *trustworthiness of content*. A valid safetensors file can contain a poisoned model. This is documented in `SECURITY_AUDIT.md §1.5 (T-14)` and in the README.

## Compliance

`AC-110`–`AC-117`, `tests/security/*`, `scripts/check_forbidden_apis.py`, Ruff `banned-api`.
