# Contributing to TensorCompact-Engine

This project is **spec-driven**. Code follows contracts, not the other way round.

## The one rule

> No feature is "done" until its acceptance criterion (`AC-XX` in `.factory/SPEC.md`) is backed by an
> executed test whose command, exit code and output are recorded in `.factory/TASKS.md`.

If something cannot be executed in your environment (no GPU, no local model), mark it `[B] BLOCKED`
with a reason. **Never mark it `[x]`.**

## Workflow

1. **Read the contracts first.** `.factory/SPEC.md` (normative), `.factory/ARCHITECTURE.md`
   (structure), `.factory/TASKS.md` (backlog), `.factory/AGENTS.md` (roles and permissions).
2. **Pick one atomic task.** Tasks list their target files; writing outside them is a contract
   violation.
3. **Implement it completely.** No `TODO`, no placeholder branch, no mock in a production path.
4. **Add tests** that would fail if the behaviour regressed.
5. **Run the gates** (below) and paste the real output into the task's Evidence line.
6. **Commit atomically.** One task per commit, message referencing the task id.

## Gates

```bash
ruff format --check .
ruff check .
mypy                      # strict; 126 source files
pytest -q -m "not gpu and not slow"
pytest -q tests/security
python scripts/validate_contracts.py
python scripts/check_forbidden_apis.py
bash scripts/scan_secrets.sh
```

All eight must pass before a change is mergeable. CI runs the same commands on Python 3.11 and 3.12.

## Style

* Type everything public. `mypy` is strict; use `cast` over `# type: ignore` where possible, and always
  give `ignore` an error code.
* Docstrings on modules are mandatory; per-symbol docstrings are encouraged (tracked gap).
* Numerical code follows `SPEC.md §6` exactly. If you think a convention is wrong, **change the spec via
  an ADR first**, then the code.
* Prefer explicit failure over silent fallback: raise a typed `TensorCompactError` subclass.
* No new dependency without a justification in `ARCHITECTURE.md §1`.

## Things that will get a change rejected

1. Claiming a speedup, compression ratio or quality number that was not measured here.
2. Marking a task `[x]` without evidence.
3. Adding `trust_remote_code=True`, `pickle`, `dill`, or `yaml.load` "temporarily".
4. Removing a failing test instead of fixing the defect.
5. Documenting a capability that does not exist.
6. Hiding a limitation from the README or `SPEC.md §12`.

## Adding a new architecture adapter

1. Add a subclass in `src/tensorcompact/surgeon/architecture_registry.py` with `model_types`.
2. Register it next to the others.
3. Add a fixture config and a test that asserts the exact `q, k, v, o, gate, up, down` projections are
   discovered, including `kv_heads == 1` and `kv_heads < heads`.
4. Update `SPEC.md §9.2` and the README support matrix.

## Adding a contraction backend

1. Implement the `ContractionBackend` protocol (`math/contraction_engine.py`).
2. Provide a real `Capability` probe — never assume availability.
3. Add an **equivalence test against eager before any timing**.
4. The backend must refuse (not silently degrade) when requested with `strict=True`.

## Reporting bugs

Include the command, the exit code, the full traceback, `tensorcompact doctor --json` output, and the
artifact manifest (redacted) if relevant.

## Code of conduct

Be precise, be kind, and do not overstate results. This project's entire value is that its claims can
be trusted.
