"""Run directories, config snapshots and reproducibility records (SPEC §3 F-17)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tensorcompact.core.io import atomic_write_json, atomic_write_text
from tensorcompact.core.provenance import (
    environment_fingerprint,
    sha256_file,
    sha256_json,
    short_hash,
)


@dataclass
class RunRecord:
    run_id: str
    directory: Path
    command: str
    config_sha256: str
    source_model_sha256: str = ""
    seed: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_json(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "command": self.command,
            "config_sha256": self.config_sha256,
            "source_model_sha256": self.source_model_sha256,
            "seed": self.seed,
            "created_at": self.created_at,
        }


class ExperimentTracker:
    """Creates and manages ``runs/<run_id>/`` directories."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def start(
        self,
        command: str,
        *,
        config: dict[str, Any] | None = None,
        seed: int = 0,
        source_model_sha256: str = "",
        run_id: str | None = None,
    ) -> RunRecord:
        config_sha = sha256_json(config or {})
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        base = run_id or f"{stamp}-{short_hash({'c': config_sha, 's': seed, 'cmd': command})}"
        directory = self.root / base
        suffix = 0
        while directory.exists():
            suffix += 1
            directory = self.root / f"{base}-{suffix}"
        directory.mkdir(parents=True, exist_ok=False)

        record = RunRecord(
            run_id=directory.name,
            directory=directory,
            command=command,
            config_sha256=config_sha,
            source_model_sha256=source_model_sha256,
            seed=seed,
        )
        atomic_write_json(directory / "run.json", record.to_json())
        atomic_write_json(directory / "environment.json", environment_fingerprint())
        if config is not None:
            atomic_write_text(
                directory / "config.yaml",
                json.dumps(config, indent=2, sort_keys=True),
            )
        return record

    def write_metrics(self, record: RunRecord, metrics: dict[str, Any]) -> None:
        for key, value in metrics.items():
            if isinstance(value, float) and value != value:  # NaN
                raise ValueError(f"metric '{key}' is NaN; refusing to record it")
        atomic_write_json(record.directory / "metrics.json", metrics)

    def record_artifacts(self, record: RunRecord, artifacts: dict[str, Path]) -> dict[str, str]:
        digests = {name: sha256_file(path) for name, path in artifacts.items() if path.is_file()}
        atomic_write_json(record.directory / "artifacts.sha256", digests)
        return digests

    def list_runs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for directory in sorted(self.root.iterdir()):
            meta = directory / "run.json"
            if not meta.is_file():
                continue
            data = json.loads(meta.read_text(encoding="utf-8"))
            metrics_path = directory / "metrics.json"
            if metrics_path.is_file():
                data["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8"))
            out.append(data)
        return out

    def resume(
        self,
        run_id: str,
        *,
        expected_config_sha256: str | None = None,
        expected_source_sha256: str | None = None,
    ) -> RunRecord:
        directory = self.root / run_id
        meta = directory / "run.json"
        if not meta.is_file():
            from tensorcompact.core.errors import IncompatibleResumeError

            raise IncompatibleResumeError(
                f"run '{run_id}' not found under {self.root}",
                hint="List runs with `tensorcompact compare --runs <dir>`.",
            )
        data = json.loads(meta.read_text(encoding="utf-8"))
        from tensorcompact.core.errors import IncompatibleResumeError

        if expected_config_sha256 is not None and data["config_sha256"] != expected_config_sha256:
            raise IncompatibleResumeError(
                "run was produced by a different configuration",
                context={"checkpoint": data["config_sha256"], "current": expected_config_sha256},
            )
        if (
            expected_source_sha256 is not None
            and data.get("source_model_sha256", "") != expected_source_sha256
        ):
            raise IncompatibleResumeError(
                "run was produced from a different source model",
                context={
                    "checkpoint": data.get("source_model_sha256", ""),
                    "current": expected_source_sha256,
                },
            )
        return RunRecord(
            run_id=data["run_id"],
            directory=directory,
            command=data["command"],
            config_sha256=data["config_sha256"],
            source_model_sha256=data.get("source_model_sha256", ""),
            seed=data.get("seed", 0),
            created_at=data.get("created_at", ""),
        )


def pid_is_free(path: Path) -> bool:
    """Advisory lock helper: a run directory with a live pid is busy."""
    lock = path / ".lock"
    if not lock.is_file():
        return True
    try:
        pid = int(lock.read_text().strip())
    except ValueError:
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return True
    return False
