# SECURITY FINDINGS — PHASE 0 SNAPSHOT

This file is a **summary**. The authoritative report is `.factory/SECURITY_AUDIT.md` (independent
`@redteam-auditor` invocation, delta at `bfc0497`).

## Counts at `bfc0497`

| Severity | Total | Verified | Still open |
| :--- | ---: | ---: | ---: |
| CRITICAL | 0 | 0 | 0 |
| HIGH | 1 | 1 | 0 |
| MEDIUM | 7 | 7 | 0 |
| LOW | 9 | 3 | 4 (1 partial, 2 accepted, 3 open) |
| **Exit-gate blockers** | **1** | **1** | **0** |

The HIGH finding (`VULN-004`) and all seven MEDIUM findings (`VULN-001/002/005/006/007/008/017`)
were remediated and **independently verified at code HEAD `1f24b06`** (`APPROVED FOR RESEARCH USE`).
Low residuals remain documented: `VULN-012` (only `q` digest with `verify=False`), `VULN-009`,
`VULN-011`, `VULN-014`; `VULN-003`/`VULN-015` are accepted. None is release-blocking under the gate.

## Remediations implemented

| Finding | Control |
| :--- | :--- |
| `VULN-004` decompression bomb | `_check_shapes` binds `in_features`/`out_features` to the stored weight/shape; MPO cores are checked against `padding_metadata`; `MAX_LAYER_ELEMENTS = 2^30` is enforced before module construction |
| `VULN-005` random bias | `has_bias` must equal the presence of `<layer>.bias` |
| `VULN-006` NaN scales | scales and zero-points must be finite before any dequantization |
| `VULN-007` backend fallback | an unavailable declared backend is rejected at load, regardless of `reference_fallback` |
| `VULN-008` layer-name injection | names must be dotted alphanumerics/underscores without dunder components; runtime and CLI register modules through `add_module`/`_modules`, never `setattr`/`getattr` |
| `VULN-010` recursion | `RecursionError` from JSON parsing is converted to a typed `ManifestSchemaError` |
| `VULN-012` tensor binding | `record.tensors` must equal the exact expected set; undeclared tensors and shapes are rejected |
| `VULN-013` symmetric NaN | `quantize_symmetric` rejects non-finite input like the affine path |

## New external surface: `serve`

The HTTP endpoint now performs real inference instead of returning a permanent `503`. Controls:

- loopback by default; non-loopback requires `--allow-remote` **and** a bearer token;
- compressed artifact must be paired with a local `--base-model`; missing base model fails closed;
- body limit 64 KiB, JSON object validation, `input_ids` must be non-negative integers,
  `max_new_tokens` clamped to `[1, 512]`;
- base model loaded with `local_files_only=True` and `trust_remote_code=False`;
- errors return a JSON `error` code and an exception *class* only — no paths, no traceback;
- returns token ids only; no tokenizer/network dependency.

Residual risks: no TLS and no rate limiting (documented; loopback/local use), TOCTOU on artifact
files (accepted local-attacker scenario), no independent re-review of the pre-existing v0.1.0 corpus.

## Conditions

1. Independent re-audit of the remediations passed on 2026-12-02 (`APPROVED FOR RESEARCH USE`).
2. `pip-audit` must run against a resolved environment in CI (the editable project cannot be audited
   directly).
3. GPU/Triton paths remain unverified and must stay disabled in production.
4. Production status is **not** granted: GPU, real-model evaluation and AC traceability remain open.
