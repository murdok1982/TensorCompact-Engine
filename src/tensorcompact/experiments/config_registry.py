"""Content-addressed configuration snapshots (AC-152)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tensorcompact.core.io import atomic_write_json, read_json_strict
from tensorcompact.core.provenance import sha256_json, short_hash


class ConfigRegistry:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def store(self, config: dict[str, Any]) -> str:
        digest = sha256_json(config)
        path = self.root / f"{short_hash(config, 16)}.json"
        payload = {"sha256": digest, "config": config}
        if not path.is_file():
            atomic_write_json(path, payload)
        return digest

    def load(self, digest_prefix: str) -> dict[str, Any]:
        for path in sorted(self.root.glob("*.json")):
            payload = read_json_strict(path)
            if str(payload.get("sha256", "")).startswith(digest_prefix):
                return payload["config"]
        raise FileNotFoundError(f"no stored config matching {digest_prefix!r}")

    def verify(self, config: dict[str, Any], expected_sha: str) -> None:
        actual = sha256_json(config)
        if actual != expected_sha:
            from tensorcompact.core.errors import IncompatibleResumeError

            raise IncompatibleResumeError(
                "configuration differs from the one recorded for this run",
                context={"expected": expected_sha, "actual": actual},
            )
