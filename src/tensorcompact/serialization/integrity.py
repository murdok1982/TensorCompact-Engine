"""SHA-256 integrity verification for artifacts (AC-112)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from tensorcompact.core.errors import IntegrityError
from tensorcompact.core.provenance import sha256_file
from tensorcompact.serialization.manifest import Manifest


@dataclass
class IntegrityReport:
    verified: bool
    files_checked: int
    failures: list[dict[str, str]] = field(default_factory=list)
    total_bytes: int = 0

    def to_json(self) -> dict[str, object]:
        return {
            "verified": self.verified,
            "files_checked": self.files_checked,
            "failures": self.failures,
            "total_bytes": self.total_bytes,
        }


def verify_files(root: Path, manifest: Manifest) -> IntegrityReport:
    """Check every declared tensor file against its recorded digest."""
    failures: list[dict[str, str]] = []
    total = 0
    for name, record in sorted(manifest.tensor_files.items()):
        path = root / name
        if not path.is_file():
            failures.append({"file": name, "reason": "missing"})
            continue
        actual = sha256_file(path)
        total += path.stat().st_size
        if actual != record.sha256:
            failures.append(
                {
                    "file": name,
                    "reason": "sha256_mismatch",
                    "expected": record.sha256,
                    "actual": actual,
                }
            )
    return IntegrityReport(
        verified=not failures,
        files_checked=len(manifest.tensor_files),
        failures=failures,
        total_bytes=total,
    )


def assert_integrity(root: Path, manifest: Manifest) -> IntegrityReport:
    report = verify_files(root, manifest)
    if not report.verified:
        first = report.failures[0]
        raise IntegrityError(
            f"artifact integrity check failed for {first.get('file')}: {first.get('reason')}",
            hint="Re-copy the artifact from a trusted source; do not patch hashes.",
            context={"failures": report.failures[:5], "checked": report.files_checked},
        )
    return report
