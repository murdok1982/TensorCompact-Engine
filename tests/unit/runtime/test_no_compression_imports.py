"""The runtime must not import the compression pipeline or the serializer (AC-146)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

RUNTIME = Path(__file__).resolve().parents[3] / "src" / "tensorcompact" / "runtime"
FORBIDDEN = (
    "tensorcompact.surgeon",
    "tensorcompact.optimizer",
    "tensorcompact.healing",
    "tensorcompact.serialization",
)


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


@pytest.mark.unit
def test_runtime_does_not_import_the_compression_pipeline() -> None:
    problems = []
    for path in RUNTIME.glob("*.py"):
        for module in _imports(path):
            if any(module.startswith(forbidden) for forbidden in FORBIDDEN):
                problems.append(f"{path.name}: {module}")
    assert not problems, problems
