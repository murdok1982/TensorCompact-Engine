"""Reproducibility records and Pareto analysis across runs."""

from __future__ import annotations

from typing import Any

from tensorcompact.core.provenance import environment_fingerprint


def reproducibility_record(seed: int, *, dtype: str, source_hash: str = "") -> dict[str, Any]:
    env = environment_fingerprint()
    return {
        "seed": seed,
        "dtype": dtype,
        "source_hash": source_hash,
        "environment": env,
        "notes": [
            "Bit-identical reproduction is only promised on the same hardware and "
            "library versions (SPEC §6.14).",
            "CUDA kernels may be non-deterministic; tolerances are documented.",
        ],
    }


def same_environment(a: dict[str, Any], b: dict[str, Any]) -> bool:
    keys = ("torch", "python", "device", "machine", "cuda")
    return all(a.get(k) == b.get(k) for k in keys)


def summarise_environment(env: dict[str, Any]) -> str:
    return (
        f"python {env.get('python')} · torch {env.get('torch')} · "
        f"{env.get('device')} · {env.get('machine')}"
    )
