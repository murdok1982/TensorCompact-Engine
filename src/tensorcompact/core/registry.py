"""Typed, read-only registries for extension points.

Registries are frozen after configuration: no subsystem may mutate global state
at runtime, which is what makes the import graph and reproducibility auditable.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Generic, TypeVar

from tensorcompact.core.errors import ConfigValidationError

T = TypeVar("T")


class Registry(Generic[T]):
    """Name-keyed registry with explicit freeze semantics."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, T] = {}
        self._frozen = False

    def register(self, name: str) -> Callable[[T], T]:
        def decorator(obj: T) -> T:
            if self._frozen:
                raise ConfigValidationError(
                    f"{self.kind} registry is frozen; cannot register '{name}'",
                    hint="Register extensions at import time, before configure().",
                )
            if name in self._items and self._items[name] is not obj:
                raise ConfigValidationError(
                    f"{self.kind} '{name}' is already registered",
                    hint="Use a unique name per implementation.",
                )
            self._items[name] = obj
            return obj

        return decorator

    def put(self, name: str, obj: T) -> None:
        self.register(name)(obj)

    def get(self, name: str) -> T:
        try:
            return self._items[name]
        except KeyError as exc:
            raise ConfigValidationError(
                f"unknown {self.kind} '{name}'",
                hint=f"Available: {', '.join(self.names()) or '(none)'}",
            ) from exc

    def names(self) -> list[str]:
        return sorted(self._items)

    def freeze(self) -> None:
        self._frozen = True

    def __contains__(self, name: object) -> bool:
        return name in self._items

    def __iter__(self) -> Iterator[tuple[str, T]]:
        return iter(sorted(self._items.items()))

    def __len__(self) -> int:
        return len(self._items)
