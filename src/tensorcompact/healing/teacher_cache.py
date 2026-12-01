"""Disk-backed teacher logits cache with explicit invalidation (AC-123/124)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from tensorcompact.core.io import atomic_write_json, read_json_strict
from tensorcompact.core.provenance import sha256_json


@dataclass(frozen=True)
class CacheKey:
    """Identity of a cache entry; any change invalidates it."""

    teacher_hash: str
    dataset_sha256: str
    temperature: float
    top_k: int | None
    seq_len: int

    def digest(self) -> str:
        return sha256_json(
            {
                "teacher": self.teacher_hash,
                "dataset": self.dataset_sha256,
                "temperature": self.temperature,
                "top_k": self.top_k,
                "seq_len": self.seq_len,
            }
        )


class TeacherCache:
    """Stores one ``.pt``-free shard per key: safetensors tensors + JSON index."""

    def __init__(self, root: Path, key: CacheKey) -> None:
        self.root = root
        self.key = key
        self.index_path = root / "index.json"
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def valid(self) -> bool:
        if not self.index_path.is_file():
            return False
        try:
            index = read_json_strict(self.index_path)
        except ValueError:
            return False
        return index.get("key") == self.key.digest()

    def invalidate_reason(self) -> str | None:
        if not self.index_path.is_file():
            return "cache_missing"
        try:
            index = read_json_strict(self.index_path)
        except ValueError:
            return "cache_corrupt"
        if index.get("key") != self.key.digest():
            changed = [
                field_name
                for field_name, current in {
                    "teacher_hash": self.key.teacher_hash,
                    "dataset_sha256": self.key.dataset_sha256,
                    "temperature": self.key.temperature,
                    "top_k": self.key.top_k,
                    "seq_len": self.key.seq_len,
                }.items()
                if index.get(field_name) != current
            ]
            return f"key_mismatch:{','.join(changed) or 'digest'}"
        return None

    def write(self, shards: list[dict[str, torch.Tensor]], metadata: dict[str, Any]) -> None:
        from safetensors.torch import save_file

        for i, shard in enumerate(shards):
            save_file(
                {k: v.contiguous() for k, v in shard.items()},
                str(self.root / f"shard_{i:05d}.safetensors"),
            )
        atomic_write_json(
            self.index_path,
            {
                "key": self.key.digest(),
                "teacher_hash": self.key.teacher_hash,
                "dataset_sha256": self.key.dataset_sha256,
                "temperature": self.key.temperature,
                "top_k": self.key.top_k,
                "seq_len": self.key.seq_len,
                "shards": len(shards),
                **metadata,
            },
        )

    def read(self) -> list[dict[str, torch.Tensor]] | None:
        from safetensors.torch import load_file

        if not self.valid:
            return None
        index = read_json_strict(self.index_path)
        out: list[dict[str, torch.Tensor]] = []
        for i in range(int(index.get("shards", 0))):
            out.append(load_file(str(self.root / f"shard_{i:05d}.safetensors")))
        return out

    def describe(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "key": self.key.digest(),
            "valid": self.valid,
            "reason": self.invalidate_reason(),
        }


def assert_cache_compatible(cache: TeacherCache) -> None:
    from tensorcompact.core.errors import IncompatibleResumeError

    reason = cache.invalidate_reason()
    if reason and reason.startswith("key_mismatch"):
        raise IncompatibleResumeError(
            f"teacher cache is incompatible: {reason}",
            hint="Delete the cache directory or change --cache-dir.",
        )
