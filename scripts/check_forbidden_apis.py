#!/usr/bin/env python3
"""Fail the build if forbidden APIs appear in the source tree.

Second, independent control behind the Ruff `banned-api` rule: lint can be
disabled inline, this scanner cannot (it has no ignore syntax).

Rules enforced (see SECURITY_AUDIT.md §2.1 and AC-186):

  * no `pickle` / `dill` / `marshal` imports
  * no `torch.load(...)` without `weights_only=True`
  * no `yaml.load(...)` without SafeLoader
  * no `trust_remote_code=True` literal
  * no `eval` / `exec` on names that look artifact-derived

Usage:
    python scripts/check_forbidden_apis.py [--root .]
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

RULES: list[tuple[re.Pattern[str], str, str]] = [
    (
        re.compile(r"^\s*(?:import|from)\s+(pickle|dill|marshal)\b", re.MULTILINE),
        "forbidden import: arbitrary deserialization (SECURITY_AUDIT §2.1)",
        "Use safetensors + JSON (ADR-006).",
    ),
    (
        re.compile(r"torch\.load\s*\((?![^)]*weights_only\s*=\s*True)"),
        "torch.load without weights_only=True",
        "Pass weights_only=True, or better: use safetensors.",
    ),
    (
        re.compile(r"yaml\.load\s*\((?![^)]*SafeLoader)"),
        "yaml.load without SafeLoader",
        "Use yaml.safe_load().",
    ),
    (
        re.compile(r"\b(?:eval|exec)\s*\(\s*(?:manifest|config|payload|user_input|raw)\b"),
        "eval/exec on artifact-derived data",
        "Never interpret artifact content as code.",
    ),
    (
        re.compile(r"subprocess\.[a-z]+\([^)]*shell\s*=\s*True"),
        "subprocess with shell=True",
        "Pass an argument list instead of a shell string.",
    ),
]

ALLOWLIST_FILES = {
    Path("scripts/check_forbidden_apis.py"),  # this scanner's own rule table
    Path("scripts/validate_contracts.py"),  # same tables, different purpose
}

SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".mypy_cache", ".ruff_cache", "node_modules"}


def trust_remote_code_calls(tree: ast.Module) -> list[int]:
    """Find real keyword arguments ``trust_remote_code=True`` (not mentions in strings)."""
    hits: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if (
                    keyword.arg == "trust_remote_code"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is True
                ):
                    hits.append(node.lineno)
    return hits


def python_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for path in root.rglob("*.py"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        out.append(path)
    return sorted(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="repository root (default: .)")
    args = parser.parse_args()
    root = Path(args.root).resolve()

    findings: list[str] = []
    for path in python_files(root):
        rel = path.relative_to(root)
        if rel in ALLOWLIST_FILES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern, label, hint in RULES:
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                findings.append(f"{rel}:{line}: {label}  → {hint}")
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for line in trust_remote_code_calls(tree):
            findings.append(
                f"{rel}:{line}: trust_remote_code=True  → "
                "Hard-coded False; models requiring it must fail closed (AC-117)."
            )

    if findings:
        print(f"{len(findings)} forbidden-API finding(s):\n")
        for f in findings:
            print(f"  {f}")
        return 1

    print(f"OK: scanned {len(python_files(root))} Python files, no forbidden APIs found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
