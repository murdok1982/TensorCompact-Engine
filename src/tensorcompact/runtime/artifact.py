"""Structural artifact protocol used by the runtime.

The runtime never imports the serialization loader: callers pass a loaded
artifact (or an explicit loader callable). This keeps the dependency graph
acyclic and makes AC-146 executable.
"""

from __future__ import annotations

from typing import Any, Protocol


class RuntimeArtifact(Protocol):
    manifest: Any

    def layer_names(self) -> list[str]: ...

    def materialise(self, name: str) -> Any: ...

    def stats(self) -> dict[str, Any]: ...


__all__ = ["RuntimeArtifact"]
