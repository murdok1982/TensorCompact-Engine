# Security Policy

TensorCompact-Engine is a **local-first** tool: it needs no network access, sends no telemetry, and
treats every model artifact as untrusted input. This document states what is guaranteed, what is
verified, and how to report a problem.

## Supported versions

| Version | Supported |
| :--- | :--- |
| 0.1.x | ✅ (research preview) |

## Reporting a vulnerability

Open a **private** security advisory on GitHub
(<https://github.com/murdok1982/TensorCompact-Engine/security/advisories/new>) or email the maintainer.
Please include: affected version, a minimal reproduction (artifact or manifest), observed vs expected
behaviour, and the impact you believe it has.

Do **not** open a public issue for anything that could be used to attack someone loading an artifact.

We aim to acknowledge within 7 days. There is no bug bounty.

## Threat model (summary)

Full model: [`.factory/SECURITY_AUDIT.md`](../.factory/SECURITY_AUDIT.md).

**Assets:** the local filesystem, source model weights, compressed artifacts, host CPU/GPU/RAM,
experiment provenance.

**Trust boundaries:** model directories, manifests, plans, configs and datasets are **untrusted**.
Dependencies are pinned. The process is trusted.

**Primary attack scenarios and mitigations**

| Scenario | Mitigation | Verified by |
| :--- | :--- | :--- |
| Pickle checkpoint executes code on load | safetensors only; `.bin` refused; AST-scanned `torch.load` usage | `tests/security/test_artifact_security.py::test_pickle_artifact_refused`, `scripts/check_forbidden_apis.py` |
| Manifest path escapes the artifact root | resolve + `is_relative_to` after symlink resolution | `test_traversal_rejected`, `test_symlink_escape_rejected` |
| Config asks for remote code | `trust_remote_code=False` hard-coded, `auto_map` rejected | `tests/security/test_artifact_security.py` |
| Tampered tensor file | per-file SHA-256 verified on every load | `test_verify_detects_tampered_tensor` |
| YAML/config deserialization gadget | `yaml.safe_load` only | `tests/security/test_hardening.py::test_yaml_python_object_rejected` |
| JSON bomb / NaN in metadata | size limit, duplicate-key and non-finite rejection | `test_json_nan_rejected`, `test_json_size_limit` |
| Silent network egress | import-graph test + `--offline` socket guard | `test_no_http_clients_anywhere`, `test_offline_guard_blocks_external_connections` |
| Executable smuggled inside an artifact | `.so`/`.pth`/`__init__.py` scan refuses to load | `test_executable_entry_refused` |
| `serve` exposed to the LAN | loopback default; remote requires `--allow-remote` + token | `runtime/serving.py`, `cli.py` |

## What integrity does *not* provide

A valid, checksummed safetensors file can still contain a malicious or degraded model. This project
guarantees **artifact integrity and loader safety**. It does not certify that weights are benign.

## Offline mode

`--offline` (default for long jobs) installs a process-wide socket guard: any attempt to connect to a
non-loopback address raises `OfflineViolationError`. First install needs network access to fetch
dependencies; after that the tool runs disconnected.

## Dependency policy

* Core dependencies are pinned by range and audited in CI with `pip-audit`.
* Optional capabilities live in extras (`hf`, `gpu`, `bnb`, `reference`).
* `pip-audit` findings must be fixed or explicitly accepted with justification in
  `SECURITY_AUDIT.md §4`.
