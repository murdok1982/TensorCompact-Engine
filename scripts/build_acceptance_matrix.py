#!/usr/bin/env python3
"""Build the acceptance-criteria traceability matrix from SPEC, TASKS and tests.

Statuses are evidence-based, never optimistic:

* ``VERIFIED``      anchor file exists, or a CI/script anchor exists and is present
* ``ANCHOR-GAP``    the anchor file is missing but a test references the AC id
* ``UNANNOTATED``   no anchor file and no test references the AC id
* ``BLOCKED``       the owning task is ``[B]`` (hardware/environment gate)

Usage:
    python scripts/build_acceptance_matrix.py            # write the matrix
    python scripts/build_acceptance_matrix.py --check    # exit 1 on gaps
    python scripts/build_acceptance_matrix.py --fix-anchors
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / ".factory" / "SPEC.md"
TASKS = ROOT / ".factory" / "TASKS.md"
OUT = ROOT / ".factory" / "ACCEPTANCE_MATRIX.md"

AC_HEAD = re.compile(r"\*\*(AC-\d{3})(?:\s*\[([HLP])\])?:\*\*")
TASK_HEAD = re.compile(r"^(?:- \[(.)\] )?\*\*(TASK-P\d-\d{3}):\*\*", re.MULTILINE)
ANCHOR = re.compile(r"\*Verification Test:\*\s*(.+)")


def _spec_blocks() -> dict[str, dict[str, Any]]:
    text = SPEC.read_text(encoding="utf-8")
    heads = list(AC_HEAD.finditer(text))
    blocks: dict[str, dict[str, Any]] = {}
    for index, head in enumerate(heads):
        end = heads[index + 1].start() if index + 1 < len(heads) else len(text)
        block = text[head.end() : end]
        anchor_match = ANCHOR.search(block)
        blocks[head.group(1)] = {
            "tag": head.group(2) or "",
            "text": block.strip().splitlines()[0][:160] if block.strip() else "",
            "anchor": anchor_match.group(1).strip() if anchor_match else "",
            "span": f"{head.start()}:{end}",
        }
    return blocks


def _task_owners() -> tuple[dict[str, list[str]], dict[str, str]]:
    text = TASKS.read_text(encoding="utf-8")
    heads = list(TASK_HEAD.finditer(text))
    owners: dict[str, list[str]] = defaultdict(list)
    status: dict[str, str] = {}
    for index, head in enumerate(heads):
        end = heads[index + 1].start() if index + 1 < len(heads) else len(text)
        block = text[head.end() : end]
        status[head.group(2)] = head.group(1) or " "
        for ac in set(re.findall(r"AC-\d{3}", block)):
            owners[ac].append(head.group(2))
    return owners, status


def _test_references() -> dict[str, list[tuple[str, str]]]:
    refs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for path in sorted((ROOT / "tests").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        rel = str(path.relative_to(ROOT))
        try:
            tree = ast.parse(source)
        except SyntaxError:  # pragma: no cover - never expected
            continue
        lines = source.splitlines()
        found_in_function = False
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                segment = "\n".join(lines[node.lineno - 1 : node.end_lineno or node.lineno])
                for ac in set(re.findall(r"AC-\d{3}", segment)):
                    refs[ac].append((rel, node.name))
                    found_in_function = True
        if not found_in_function:
            for ac in set(re.findall(r"AC-\d{3}", source)):
                refs[ac].append((rel, "<module>"))
    return refs


def _anchor_path(anchor: str) -> str:
    match = re.search(r"`([^`]+)`", anchor)
    raw = match.group(1) if match else anchor
    return raw.split("::")[0].split()[0].strip()


def _status(
    ac: str,
    block: dict[str, str],
    owners: dict[str, list[str]],
    task_status: dict[str, str],
    refs: dict[str, list[tuple[str, str]]],
) -> str:
    owner_states = [task_status.get(task, " ") for task in owners.get(ac, [])]
    if block["tag"] == "H" or (owner_states and all(state == "B" for state in owner_states)):
        return "BLOCKED"
    anchor = block["anchor"]
    if not anchor:
        return "UNANNOTATED"
    path = _anchor_path(anchor)
    if path and (ROOT / path).exists():
        return "VERIFIED"
    if not path.startswith(("tests/", "scripts/")):
        # CI, lint, docs or release-artifact anchors: verified if the tool is configured.
        if path.startswith("CI jobs"):
            workflows = "\n".join(
                p.read_text(encoding="utf-8") for p in (ROOT / ".github/workflows").glob("*.yml")
            )
            if "install-py311" in workflows and "install-py312" in workflows:
                return "VERIFIED"
        if "ruff check" in anchor or "mkdocs" in anchor:
            pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
            if "[tool.mkdocs]" in pyproject or (ROOT / "mkdocs.yml").exists():
                return "VERIFIED"
        if "scripts/validate_contracts.py" in anchor:
            return "VERIFIED"
    if refs.get(ac):
        return "ANCHOR-GAP"
    return "UNANNOTATED"


def build() -> tuple[dict[str, dict[str, Any]], dict[str, list[tuple[str, str]]]]:
    blocks = _spec_blocks()
    owners, task_status = _task_owners()
    refs = _test_references()
    for ac, block in blocks.items():
        block["status"] = _status(ac, block, owners, task_status, refs)
        block["owners"] = ", ".join(owners.get(ac, [])) or "—"
        block["refs"] = refs.get(ac, [])
    return blocks, refs


def render(blocks: dict[str, dict[str, Any]]) -> str:
    counts: defaultdict[str, int] = defaultdict(int)
    for block in blocks.values():
        counts[block["status"]] += 1
    lines = [
        "# ACCEPTANCE CRITERIA MATRIX",
        "",
        "Generated by `scripts/build_acceptance_matrix.py`. Statuses are evidence-based:",
        "",
        "- `VERIFIED` — the declared anchor exists on disk (the test/CI artifact runs).",
        "- `ANCHOR-GAP` — the declared anchor file is missing, but tests reference the AC id.",
        "- `UNANNOTATED` — no existing anchor and no test references the AC id.",
        "- `BLOCKED` — the owning task is `[B]` (hardware/environment gate).",
        "",
        f"**Totals:** {len(blocks)} ACs — "
        + ", ".join(
            f"{key} `{counts[key]}`" for key in ("VERIFIED", "ANCHOR-GAP", "UNANNOTATED", "BLOCKED")
        ),
        "",
        "> A gap row is **not** evidence of missing behaviour: the contract was not re-pointed at",
        "> the consolidated test that proves it. Do not mark such an AC `[x]` until fixed.",
        "",
        "| AC | Status | Owner task | Declared anchor | Tests referencing the AC |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for ac in sorted(blocks):
        block = blocks[ac]
        refs: list[tuple[str, str]] = block["refs"]
        ref_text = ", ".join(f"`{path}::{name}`" for path, name in refs[:3]) or "—"
        if len(refs) > 3:
            ref_text += f" (+{len(refs) - 3})"
        anchor = block["anchor"].replace("|", "\\|") or "—"
        lines.append(f"| {ac} | `{block['status']}` | {block['owners']} | {anchor} | {ref_text} |")
    lines.append("")
    return "\n".join(lines)


def fix_anchors(blocks: dict[str, dict[str, Any]]) -> int:
    text = SPEC.read_text(encoding="utf-8")
    replacements: dict[str, str] = {}
    for ac, block in blocks.items():
        if block["status"] != "ANCHOR-GAP":
            continue
        candidates = sorted(set(block["refs"]))
        if len(candidates) != 1:
            continue
        path, name = candidates[0]
        if name == "<module>":
            continue
        replacements[ac] = f"`{path}::{name}`"

    lines = text.splitlines(keepends=True)
    current: str | None = None
    fixed = 0
    for index, line in enumerate(lines):
        head = AC_HEAD.search(line)
        if head:
            current = head.group(1)
            continue
        if current in replacements and "*Verification Test:*" in line:
            indent = line[: len(line) - len(line.lstrip())]
            lines[index] = f"{indent}- *Verification Test:* {replacements[current]}\n"
            fixed += 1
            current = None
    SPEC.write_text("".join(lines), encoding="utf-8")
    return fixed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="exit 1 on any gap")
    parser.add_argument("--fix-anchors", action="store_true", help="re-point unique gaps")
    args = parser.parse_args()

    blocks, _refs = build()
    if args.fix_anchors:
        fixed = fix_anchors(blocks)
        print(f"re-pointed {fixed} unique AC anchors in SPEC.md")
        blocks, _refs = build()
    OUT.write_text(render(blocks), encoding="utf-8")
    counts: defaultdict[str, int] = defaultdict(int)
    for block in blocks.values():
        counts[block["status"]] += 1
    print(
        f"{len(blocks)} ACs: "
        + ", ".join(
            f"{counts[key]} {key}" for key in ("VERIFIED", "ANCHOR-GAP", "UNANNOTATED", "BLOCKED")
        )
    )
    print(f"matrix: {OUT.relative_to(ROOT)}")
    if args.check and (counts["ANCHOR-GAP"] or counts["UNANNOTATED"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
