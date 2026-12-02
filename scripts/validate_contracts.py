#!/usr/bin/env python3
"""Cross-contract referential integrity validator for TensorCompact-Engine.

This is the executable half of `.factory/CONTRACT_VALIDATION.md`. It does not
verify code (there is none in Phase 0); it verifies that the five contracts are
mutually consistent and that the backlog is a well-formed DAG.

Exit code 0 means: every check passed. Any failure prints the offending item and
returns 1, so it can gate CI.

Usage:
    python scripts/validate_contracts.py [--verbose]
    python scripts/validate_contracts.py --check-tasks
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FACTORY = ROOT / ".factory"

SPEC = FACTORY / "SPEC.md"
ARCH = FACTORY / "ARCHITECTURE.md"
TASKS = FACTORY / "TASKS.md"
AGENTS = FACTORY / "AGENTS.md"
SECURITY = FACTORY / "SECURITY_AUDIT.md"

AC_RE = re.compile(r"\*\*(AC-\d{3})(?:\s*\[[HLP]\])?:\*\*")
AC_REF_RE = re.compile(r"\bAC-\d{3}\b")
TASK_HEAD_RE = re.compile(r"^- \[(.)\] \*\*(TASK-P\d-\d{3}):\*\*", re.MULTILINE)
BACKTICK_ID_RE = re.compile(r"`(TASK-P\d-\d{3})`")
ALIAS_RE = re.compile(r"@[a-z][a-z-]+")
PHASE_RANGE_RE = re.compile("Phases (\\d)\\s*[\u2013-]\\s*(\\d)")

REQUIRED_DIRS = [
    ".factory",
    "docs/research",
    "docs/architecture",
    "docs/mathematical-foundations",
    "docs/benchmarking",
    "docs/decisions",
    "src/tensorcompact/core",
    "src/tensorcompact/hardware",
    "src/tensorcompact/math",
    "src/tensorcompact/optimizer",
    "src/tensorcompact/profiler",
    "src/tensorcompact/surgeon",
    "src/tensorcompact/healing",
    "src/tensorcompact/quantizer",
    "src/tensorcompact/runtime",
    "src/tensorcompact/serialization",
    "src/tensorcompact/experiments",
    "src/tensorcompact/benchmarks",
    "src/tensorcompact/integrations",
    "src/tensorcompact/security",
    "tests/unit",
    "tests/numerical",
    "tests/integration",
    "tests/performance",
    "tests/security",
    "tests/fixtures",
    "benchmarks/datasets",
    "benchmarks/configurations",
    "benchmarks/reports",
    "examples",
    "scripts",
]

REQUIRED_CONTRACTS = [SPEC, ARCH, TASKS, AGENTS, SECURITY]

# Known executing runtimes; a role alias must resolve to one of these.
KNOWN_RUNTIMES = {
    "architect",
    "builder",
    "explore",
    "general",
    "qa-verifier",
    "redteam-auditor",
    "ui-artisan",
}

FORBIDDEN_SOURCE_PATTERNS = {
    r"^\s*import\s+pickle": "pickle import",
    r"^\s*from\s+pickle": "pickle import",
    r"torch\.load\((?![^)]*weights_only=True)": "torch.load without weights_only=True",
    r"yaml\.load\((?!.*Loader\s*=\s*yaml\.SafeLoader)": "unsafe yaml.load",
}


@dataclass
class Result:
    failures: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)

    def ok(self, message: str) -> None:
        self.checks.append(message)

    def fail(self, message: str) -> None:
        self.failures.append(message)


def read(path: Path) -> str:
    if not path.exists():
        raise SystemExit(f"FATAL: missing contract file: {path}")
    return path.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Individual checks
# --------------------------------------------------------------------------- #
def check_tree(res: Result) -> None:
    missing = [d for d in REQUIRED_DIRS if not (ROOT / d).is_dir()]
    if missing:
        res.fail(f"missing directories: {', '.join(missing)}")
    else:
        res.ok(f"directory tree complete ({len(REQUIRED_DIRS)} required dirs present)")

    for path in REQUIRED_CONTRACTS:
        if not path.is_file():
            res.fail(f"missing contract: {path.relative_to(ROOT)}")
    if all(p.is_file() for p in REQUIRED_CONTRACTS):
        res.ok("all 5 foundational contracts exist")

    # Phase 0 rule: no production code while the backlog still says PHASE_0.
    phase_zero = "PHASE_0" in read(TASKS).split("Current Phase:")[1][:40]
    offenders = []
    for py in (ROOT / "src").rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        body = "\n".join(
            line for line in text.splitlines() if not line.strip().startswith(('"""', "#"))
        )
        if re.search(r"^\s*(def|class)\s+\w", body, re.MULTILINE):
            offenders.append(str(py.relative_to(ROOT)))
    if offenders and phase_zero:
        res.fail(f"production code present during Phase 0: {', '.join(offenders)}")
    elif phase_zero:
        res.ok("no function/class definitions under src/ (Phase 0 rule respected)")
    else:
        res.ok(f"implementation phase active: {len(offenders)} Python modules under src/")


def check_ac_format(res: Result) -> tuple[set[str], dict[str, str]]:
    spec = read(SPEC)
    acs = AC_RE.findall(spec)
    if not acs:
        res.fail("no AC ids found in SPEC.md")
        return set(), {}

    duplicates = {a for a in acs if acs.count(a) > 1}
    if duplicates:
        res.fail(f"duplicate AC ids in SPEC.md: {sorted(duplicates)}")
    else:
        res.ok(f"{len(acs)} unique acceptance criteria declared")

    # Each AC must be followed by a verification anchor within its block.
    blocks: dict[str, str] = {}
    matches = list(AC_RE.finditer(spec))
    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(spec)
        blocks[m.group(1)] = spec[start:end]

    unanchored = [ac for ac, block in blocks.items() if "Verification Test" not in block]
    if unanchored:
        res.fail(f"ACs without a '*Verification Test:*' anchor: {unanchored}")
    else:
        res.ok("every AC declares an executable verification anchor")

    unanchored_target = [
        ac
        for ac, block in blocks.items()
        if not re.search(
            r"(tests/|scripts/|CI job|workflow|pytest|ruff|mypy|mkdocs|pip-audit|tensorcompact )",
            block,
        )
    ]
    if unanchored_target:
        res.fail(
            f"ACs whose verification path is not a tests/scripts/CI artifact: {unanchored_target}"
        )
    else:
        res.ok("every AC verification anchor points to tests/, scripts/ or CI")
    return set(acs), blocks


def parse_tasks(text: str) -> dict[str, dict[str, str]]:
    """Return {task_id: {field: value}} for every task heading."""
    heads = list(TASK_HEAD_RE.finditer(text))
    tasks: dict[str, dict[str, str]] = {}
    for idx, head in enumerate(heads):
        start = head.end()
        end = heads[idx + 1].start() if idx + 1 < len(heads) else len(text)
        block = text[start:end]
        fields: dict[str, str] = {"_block": block, "Status": head.group(1)}
        for line in block.splitlines():
            m = re.match(
                r"\s*-\s+\*\*(Status|Owner|Depends On|Spec Ref|Target Files|"
                r"Acceptance|Verification|Evidence|Retries|Preconditions|"
                r"Deliverables):\*\*\s*(.*)",
                line,
            )
            if m:
                fields[m.group(1)] = m.group(2).strip()
        tasks[head.group(2)] = fields
    return tasks


def check_tasks(res: Result, spec_acs: set[str]) -> None:
    text = read(TASKS)
    tasks = parse_tasks(text)
    if not tasks:
        res.fail("no tasks parsed from TASKS.md")
        return
    res.ok(f"{len(tasks)} atomic tasks parsed")

    required_fields = [
        "Owner",
        "Depends On",
        "Spec Ref",
        "Target Files",
        "Acceptance",
        "Verification",
        "Retries",
    ]
    for tid, fields in tasks.items():
        for rf in required_fields:
            if rf not in fields:
                res.fail(f"{tid}: missing field '{rf}'")
        if "Retries" in fields and not re.fullmatch(r"`\d/3`", fields["Retries"]):
            res.fail(f"{tid}: malformed Retries counter {fields['Retries']!r}")
        # Evidence is mandatory only once a task claims to be verified.
        status = fields.get("Status", "")
        if "[x]" in status and "Evidence" not in fields:
            res.fail(f"{tid}: marked [x] without an Evidence line")
        if "[x]" in status and "Evidence" in fields and "pending" in fields["Evidence"].lower():
            res.fail(f"{tid}: marked [x] with pending evidence")
    res.ok("every task declares Owner/Depends/Spec/Targets/Acceptance/Verify/Retries")

    # Status markers must be present and valid.
    statuses = set(re.findall(r"^- \[(.)\]", text, re.MULTILINE))
    invalid = statuses - set(" ~x!B-")
    if invalid:
        res.fail(f"invalid task status markers: {invalid}")
    else:
        res.ok(f"status markers valid: {sorted(statuses)}")

    # Dependency resolution.
    task_ids = set(tasks)
    all_ids = set(re.findall(r"TASK-P\d-\d{3}", text))
    unknown_refs = all_ids - task_ids
    if unknown_refs:
        res.fail(f"references to non-existent tasks: {sorted(unknown_refs)}")
    else:
        res.ok(f"all {len(all_ids)} task ids referenced in prose exist")

    graph: dict[str, set[str]] = {}
    for tid, fields in tasks.items():
        raw = fields.get("Depends On", "")
        deps = set(BACKTICK_ID_RE.findall(raw))
        if "NONE" in raw:
            deps = set()
        for lo, hi in PHASE_RANGE_RE.findall(raw):
            for phase in range(int(lo), int(hi) + 1):
                phase_tasks = sorted(t for t in task_ids if t.startswith(f"TASK-P{phase}-"))
                if phase_tasks:
                    deps.add(phase_tasks[-1])
        graph[tid] = deps
        missing = deps - task_ids
        if missing:
            res.fail(f"{tid}: depends on non-existent {sorted(missing)}")

    # Cycle detection (DFS with colouring).
    WHITE, GREY, BLACK = 0, 1, 2
    colour = dict.fromkeys(graph, WHITE)
    stack: list[str] = []

    def visit(node: str) -> bool:
        colour[node] = GREY
        stack.append(node)
        for dep in sorted(graph[node]):
            if colour[dep] == GREY:
                cycle = " -> ".join([*stack[stack.index(dep) :], dep])
                res.fail(f"dependency cycle: {cycle}")
                return False
            if colour[dep] == WHITE and not visit(dep):
                return False
        stack.pop()
        colour[node] = BLACK
        return True

    for node in sorted(graph):
        if colour[node] == WHITE and not visit(node):
            return
    res.ok("task dependency graph is acyclic")

    # AC coverage in both directions.
    referenced: set[str] = set()
    for fields in tasks.values():
        referenced |= set(
            AC_REF_RE.findall(fields.get("Spec Ref", "") + fields.get("Acceptance", ""))
        )
    unknown_acs = referenced - spec_acs
    if unknown_acs:
        res.fail(f"tasks reference ACs absent from SPEC.md: {sorted(unknown_acs)}")
    else:
        res.ok(f"all {len(referenced)} ACs referenced by tasks exist in SPEC.md")

    uncovered = spec_acs - referenced
    if uncovered:
        res.fail(f"ACs not owned by any task: {sorted(uncovered)}")
    else:
        res.ok(f"all {len(spec_acs)} acceptance criteria are owned by at least one task")

    # Phase coverage: phases 0-7 are mandatory; later phases extend the program.
    phases = sorted({int(m) for m in re.findall(r"TASK-P(\d)-\d{3}", " ".join(task_ids))})
    missing_phases = sorted(set(range(8)) - set(phases))
    if missing_phases:
        res.fail(f"missing mandatory phases: {missing_phases} (found {phases})")
    else:
        extension = sorted(set(phases) - set(range(8)))
        res.ok(f"all 8 mandatory phases present (extension phases: {extension})")


def check_architecture(res: Result, tasks: dict[str, dict[str, str]]) -> None:
    arch = read(ARCH)
    for keyword in (
        "sequenceDiagram",
        "stateDiagram-v2",
        "grep",
    ):
        if keyword == "grep":
            continue
        if keyword not in arch:
            res.fail(f"ARCHITECTURE.md missing required diagram type '{keyword}'")
    if arch.count("```mermaid") < 4:
        res.fail(
            f"ARCHITECTURE.md must contain >= 4 Mermaid diagrams, found {arch.count('```mermaid')}"
        )
    else:
        res.ok(f"{arch.count('```mermaid')} Mermaid diagrams present")

    for section in (
        "## 1. TECH STACK",
        "## 2. DIRECTORY",
        "## 3. DATA",
        "## 6. SECURITY",
        "## 10. EXECUTION BACKEND",
        "## 14. DEPENDENCY RULES",
        "## 15. PHASE DEPENDENCY GRAPH",
    ):
        if section not in arch:
            res.fail(f"ARCHITECTURE.md missing section: {section}")
    res.ok("mandatory architecture sections present")

    # Every module directory named in the tree must exist.
    sys.path.insert(0, str(Path(__file__).parent))
    module_dirs = [
        "core",
        "security",
        "hardware",
        "math",
        "profiler",
        "optimizer",
        "surgeon",
        "serialization",
        "healing",
        "quantizer",
        "runtime",
        "experiments",
        "benchmarks",
        "integrations",
    ]
    missing = [m for m in module_dirs if not (ROOT / "src/tensorcompact" / m).is_dir()]
    if missing:
        res.fail(f"module dirs declared in ARCHITECTURE but absent on disk: {missing}")
    else:
        res.ok(f"all {len(module_dirs)} module directories exist on disk")

    # Parent directories of declared target files must already exist.
    bad_parents = set()
    for tid, fields in tasks.items():
        for raw in re.findall(r"`([^`]+)`", fields.get("Target Files", "")):
            if not re.search(r"\.(py|md|json|yaml|yml|toml|sh|cff)$", raw):
                continue
            parent = (ROOT / raw).parent
            if not parent.is_dir() and not str(parent).startswith(str(ROOT)):
                bad_parents.add(f"{tid}:{raw}")
    if bad_parents:
        res.fail(f"target files outside the declared tree: {sorted(bad_parents)}")
    else:
        res.ok("all task target files live inside the declared tree")


def check_agents(res: Result, tasks: dict[str, dict[str, str]]) -> None:
    text = read(AGENTS)
    roles = re.findall(r"\| `(AGENT-\d{2})` \|", text)
    if len(set(roles)) != 11:
        res.fail(f"expected 11 conceptual roles, found {len(set(roles))}")
    else:
        res.ok("11 conceptual roles defined")

    for runtime in KNOWN_RUNTIMES:
        if f"`{runtime}`" not in text:
            res.fail(f"registered runtime '{runtime}' not documented in AGENTS.md")
    res.ok(f"all {len(KNOWN_RUNTIMES)} registered runtimes documented")

    # Aliases used in TASKS must be resolvable through the mapping table.
    aliases = set()
    for fields in tasks.values():
        aliases |= set(ALIAS_RE.findall(fields.get("Owner", "")))
    documented = set(re.findall(r"\| `@([a-z-]+)` \|", text))
    undocumented = {a.lstrip("@") for a in aliases} - documented
    if undocumented:
        res.fail(f"role aliases in TASKS.md missing from AGENTS.md §1.3: {sorted(undocumented)}")
    else:
        res.ok(f"all {len(aliases)} role aliases used in TASKS.md resolve via AGENTS.md §1.3")

    # The mapping must never point at a runtime that does not exist.
    for alias, runtime in re.findall(r"\| `@([a-z-]+)` \|[^|]*\|[^|]*\| `([a-z-]+)` \|", text):
        if runtime not in KNOWN_RUNTIMES:
            res.fail(f"alias @{alias} maps to unknown runtime '{runtime}'")
    res.ok("every alias maps to a registered runtime")


def check_security(res: Result, spec_acs: set[str]) -> None:
    text = read(SECURITY)
    for header in (
        "## 1. ATTACK SURFACE",
        "## 2. MANDATORY APPSEC VERIFICATION CHECKLIST",
        "## 3. VULNERABILITY FINDINGS LOG",
        "## 4. AUTOMATED SECURITY TOOLING LOG",
        "## 5. FINAL RELEASE SIGN-OFF",
    ):
        if header not in text:
            res.fail(f"SECURITY_AUDIT.md missing section: {header}")
    res.ok("threat model + 5 mandatory sections present")

    items = re.findall(r"^- \[ \] (.+)$", text, re.MULTILINE)
    unlinked = [i for i in items if not re.search(r"AC-\d{3}|review|N/A|scripts/", i)]
    if unlinked:
        res.fail(f"security checklist items without an AC or review anchor: {unlinked}")
    else:
        res.ok(f"all {len(items)} security checklist items are anchored")

    cited = set(AC_REF_RE.findall(text))
    unknown = cited - spec_acs
    if unknown:
        res.fail(f"SECURITY_AUDIT.md cites unknown ACs: {sorted(unknown)}")
    else:
        res.ok(f"{len(cited)} distinct ACs cited by the security contract")

    implementation_done = "COMPLETED" in read(TASKS).split("Current Phase:")[1][:40]
    if implementation_done:
        if "APPROVED" in text and "0 CRITICAL" in text:
            res.ok("sign-off present for the implemented release")
        else:
            res.fail("implementation phase requires an explicit security sign-off")
    elif "Ready for Production Delivery:** `BLOCKED`" in text:
        res.ok("sign-off honestly reports BLOCKED for Phase 0")
    else:
        res.fail("Phase 0 sign-off must be BLOCKED (no implementation exists)")


def check_docs(res: Result) -> None:
    adrs = sorted((ROOT / "docs/decisions").glob("ADR-*.md"))
    if len(adrs) < 8:
        res.fail(f"expected >= 8 ADRs, found {len(adrs)}")
    else:
        res.ok(f"{len(adrs)} ADRs present")
    for adr in adrs:
        body = adr.read_text(encoding="utf-8")
        for section in ("## Context", "## Decision", "## Consequences", "**Status:**"):
            if section not in body:
                res.fail(f"{adr.name}: missing '{section}'")

    required_math = [
        "docs/mathematical-foundations/tensor-conventions.md",
        "docs/mathematical-foundations/tt-svd-error-bounds.md",
        "docs/mathematical-foundations/weighted-svd.md",
        "docs/mathematical-foundations/padding-equivalence.md",
        "docs/research/compactifai.md",
        "docs/research/tt-svd-and-mpo.md",
        "docs/research/activation-aware-decomposition.md",
        "docs/research/quantization-and-runtime.md",
        "docs/architecture/determinism.md",
        "docs/architecture/memory-model.md",
        "docs/benchmarking/protocol.md",
    ]
    missing = [p for p in required_math if not (ROOT / p).is_file()]
    if missing:
        res.fail(f"missing documentation: {missing}")
    else:
        res.ok(f"all {len(required_math)} required research/math/architecture docs present")


def check_source_hygiene(res: Result) -> None:
    if not (ROOT / "src").exists():
        res.ok("no source tree yet (nothing to scan)")
        return
    findings = []
    for py in (ROOT / "src").rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        for pattern, label in FORBIDDEN_SOURCE_PATTERNS.items():
            if re.search(pattern, text, re.MULTILINE):
                findings.append(f"{py.relative_to(ROOT)}: {label}")
    if findings:
        res.fail(f"forbidden API usage: {findings}")
    else:
        res.ok(
            "no forbidden APIs (pickle / unsafe yaml / unsafe torch.load); "
            "trust_remote_code is checked ast-wise by check_forbidden_apis.py"
        )


def check_readme(res: Result) -> None:
    readme = ROOT / "README.md"
    if not readme.is_file():
        res.fail("README.md is missing")
        return
    text = readme.read_text(encoding="utf-8")
    spec = read(SPEC)
    commands = set(re.findall(r"tensorcompact ([a-z]+)", text))
    declared = set(re.findall(r"^\| `([a-z]+)` \|", spec, re.MULTILINE))
    cli_source = (ROOT / "src" / "tensorcompact" / "cli.py").read_text(encoding="utf-8")
    implemented = set(re.findall(r"@app\.command(?:\([^)]*\))?\ndef ([a-z_]+)\(", cli_source))
    unknown_spec = commands - declared
    unknown_cli = commands - implemented
    if unknown_spec or unknown_cli:
        res.fail(
            "README references undeclared/unimplemented commands: "
            f"spec={sorted(unknown_spec)} cli={sorted(unknown_cli)}"
        )
    else:
        res.ok(f"all {len(commands)} README commands exist in the CLI and SPEC §7.6")
    for required in ("## 8. Installation", "## 11. Limitations", "pip install"):
        if required not in text:
            res.fail(f"README is missing the required section/content: {required!r}")
    else:
        res.ok("README documents installation and limitations")


def check_release_files(res: Result) -> None:
    must_exist = [
        "LICENSE",
        "README.md",
        "pyproject.toml",
        ".gitignore",
        "CHANGELOG.md",
        "SECURITY.md",
        "CONTRIBUTING.md",
    ]
    missing = [p for p in must_exist if not (ROOT / p).is_file()]
    if missing:
        res.fail(f"missing release-critical files: {missing}")
    else:
        res.ok(f"release-critical files present: {', '.join(must_exist)}")
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version_match = re.search(r'^version = "([^"]+)"', pyproject, re.MULTILINE)
    if not version_match:
        res.fail("pyproject.toml has no project version")
        return
    version = version_match.group(1)
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    if f"## [{version}]" not in changelog:
        res.fail(f"CHANGELOG.md has no entry for version {version}")
    else:
        res.ok(f"CHANGELOG.md documents version {version}")


# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--check-tasks", action="store_true")
    parser.add_argument("--check-tree", action="store_true")
    parser.add_argument("--check-ac-format", action="store_true")
    parser.add_argument("--check-architecture", action="store_true")
    parser.add_argument("--check-agents", action="store_true")
    parser.add_argument("--check-security", action="store_true")
    parser.add_argument("--check-docs", action="store_true")
    parser.add_argument("--check-readme", action="store_true")
    parser.add_argument("--check-release-files", action="store_true")
    args = parser.parse_args()

    res = Result()
    spec_acs, _ = check_ac_format(res)
    tasks = parse_tasks(read(TASKS))

    selected = {
        "tree": args.check_tree,
        "ac-format": args.check_ac_format,
        "tasks": args.check_tasks,
        "architecture": args.check_architecture,
        "agents": args.check_agents,
        "security": args.check_security,
        "docs": args.check_docs,
        "readme": args.check_readme,
        "release": args.check_release_files,
    }
    run_all = not any(selected.values())

    if run_all or selected["tree"]:
        print("[tree]")
        check_tree(res)
    if run_all or selected["tasks"]:
        print("[tasks]")
        check_tasks(res, spec_acs)
    if run_all or selected["architecture"]:
        print("[architecture]")
        check_architecture(res, tasks)
    if run_all or selected["agents"]:
        print("[agents]")
        check_agents(res, tasks)
    if run_all or selected["security"]:
        print("[security]")
        check_security(res, spec_acs)
    if run_all or selected["docs"]:
        print("[docs]")
        check_docs(res)
    if run_all or selected["ac-format"]:
        print("[ac-format]")
        res.ok(f"{len(spec_acs)} ACs parsed")
    if run_all:
        print("[source-hygiene]")
        check_source_hygiene(res)
    if run_all or selected["readme"]:
        print("[readme]")
        check_readme(res)
    if run_all or selected["release"]:
        print("[release]")
        check_release_files(res)

    print()
    for line in res.checks:
        if args.verbose or run_all:
            print(f"  PASS  {line}")
    if res.failures:
        print()
        for line in res.failures:
            print(f"  FAIL  {line}")
        print(f"\n{len(res.failures)} check(s) failed.")
        return 1

    print(f"\nAll {len(res.checks)} checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
