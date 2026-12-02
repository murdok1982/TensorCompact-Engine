#!/usr/bin/env python3
"""Apply audited AC→test mappings to SPEC.md.

Reads `.factory/audit/anchor-map-*.json` (produced by the verification agents)
and rewrites only the `*Verification Test:*` line of each mapped AC. It never
guesses: entries marked `unmapped` are left untouched, and a mapping whose file
or function does not exist is rejected.

Usage:
    python scripts/apply_anchor_maps.py [--check]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / ".factory" / "SPEC.md"
MAP_DIR = ROOT / ".factory" / "audit"
AC_HEAD = re.compile(r"\*\*(AC-\d{3})(?:\s*\[[HLP]\])?:\*\*")


def load_maps() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for path in sorted(MAP_DIR.glob("anchor-map-*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for ac, entry in data.items():
            if not re.fullmatch(r"AC-\d{3}", ac):
                continue
            if entry.get("unmapped"):
                continue
            target = entry.get("test")
            if not target:
                continue
            mapping[ac] = str(target)
    return mapping


def validate(mapping: dict[str, str]) -> list[str]:
    problems: list[str] = []
    for ac, target in mapping.items():
        path_part, _, function = target.partition("::")
        path_part = path_part.split()[0]
        path = ROOT / path_part
        if not path.is_file():
            problems.append(f"{ac}: missing file {path_part}")
        elif (
            function
            and path.suffix == ".py"
            and f"def {function}" not in path.read_text(encoding="utf-8")
        ):
            problems.append(f"{ac}: {function} not found in {path_part}")
    return problems


def apply(mapping: dict[str, str]) -> int:
    lines = SPEC.read_text(encoding="utf-8").splitlines(keepends=True)
    current: str | None = None
    changed = 0
    for index, line in enumerate(lines):
        head = AC_HEAD.search(line)
        if head:
            current = head.group(1)
            continue
        if current in mapping and "*Verification Test:*" in line:
            indent = line[: len(line) - len(line.lstrip())]
            lines[index] = f"{indent}- *Verification Test:* `{mapping[current]}`\n"
            changed += 1
            current = None
    SPEC.write_text("".join(lines), encoding="utf-8")
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    mapping = load_maps()
    problems = validate(mapping)
    if problems:
        print("invalid mappings:")
        for problem in problems:
            print(f"  {problem}")
        return 1
    print(f"{len(mapping)} valid mappings")
    if args.check:
        return 0
    changed = apply(mapping)
    print(f"re-pointed {changed} AC anchors in SPEC.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
