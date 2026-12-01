"""Format version migration registry (AC-116).

No migration exists for v1.0 (it is the current version). The registry exists so
that a future format change has exactly one place to be declared and tested.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tensorcompact.core.errors import FormatVersionError

Migration = Callable[[dict[str, Any]], dict[str, Any]]

MIGRATIONS: dict[tuple[str, str], Migration] = {}
CURRENT_VERSION = "1.0"
SUPPORTED_SOURCE_VERSIONS = ("1.0",)


def register(source: str, target: str) -> Callable[[Migration], Migration]:
    def decorator(fn: Migration) -> Migration:
        MIGRATIONS[(source, target)] = fn
        return fn

    return decorator


def migrate(raw: dict[str, Any], source: str, target: str = CURRENT_VERSION) -> dict[str, Any]:
    """Apply the migration chain ``source -> target`` or refuse."""
    if source == target:
        return raw
    if source not in SUPPORTED_SOURCE_VERSIONS:
        raise FormatVersionError(
            f"unsupported source format version {source!r}",
            hint=f"Supported: {', '.join(SUPPORTED_SOURCE_VERSIONS)}",
            context={"source": source, "target": target},
        )
    chain: list[Migration] = []
    current = source
    while current != target:
        step = MIGRATIONS.get((current, target))
        if step is None:
            raise FormatVersionError(
                f"no migration path from {source!r} to {target!r}",
                hint="Upgrade the artifact with a supported writer version.",
            )
        chain.append(step)
        current = target
    result = raw
    for step in chain:
        result = step(result)
    return result


def available_versions() -> list[str]:
    return sorted({s for s, _ in MIGRATIONS} | {CURRENT_VERSION})
