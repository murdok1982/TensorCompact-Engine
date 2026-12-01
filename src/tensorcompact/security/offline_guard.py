"""Offline enforcement: a process-wide socket guard (AC-175).

Installed *before* model loading so a dependency cannot quietly phone home.
"""

from __future__ import annotations

import contextlib
import socket
from collections.abc import Iterator
from typing import Any

from tensorcompact.core.errors import OfflineViolationError

_INSTALLED = False
_ORIGINAL_CONNECT: Any = None
_ORIGINAL_CONNECT_EX: Any = None


def _blocked(*_args: Any, **_kwargs: Any) -> Any:
    raise OfflineViolationError(
        "network access attempted while --offline is active",
        hint="Remove --offline only if you really intend network access.",
    )


def _is_local(sock: socket.socket, address: Any) -> bool:
    if sock.family == getattr(socket, "AF_UNIX", -1):
        return True
    if not isinstance(address, tuple) or not address:
        return False
    host = str(address[0])
    # 0.0.0.0 is only ever matched when *binding*, never when connecting out.
    return host in {"127.0.0.1", "::1", "localhost", "0.0.0.0"}  # noqa: S104


def install() -> None:
    """Patch ``socket.connect``/``connect_ex`` to reject non-local endpoints."""
    global _INSTALLED, _ORIGINAL_CONNECT, _ORIGINAL_CONNECT_EX
    if _INSTALLED:
        return
    _ORIGINAL_CONNECT = socket.socket.connect
    _ORIGINAL_CONNECT_EX = socket.socket.connect_ex

    def connect(sock: socket.socket, address: Any) -> Any:
        if _is_local(sock, address):
            return _ORIGINAL_CONNECT(sock, address)
        return _blocked()

    def connect_ex(sock: socket.socket, address: Any) -> Any:
        if _is_local(sock, address):
            return _ORIGINAL_CONNECT_EX(sock, address)
        return _blocked()

    socket.socket.connect = connect  # type: ignore[method-assign,assignment]
    socket.socket.connect_ex = connect_ex  # type: ignore[method-assign,assignment]
    _INSTALLED = True


def uninstall() -> None:
    global _INSTALLED
    if not _INSTALLED:
        return
    socket.socket.connect = _ORIGINAL_CONNECT  # type: ignore[method-assign]
    socket.socket.connect_ex = _ORIGINAL_CONNECT_EX  # type: ignore[method-assign]
    _INSTALLED = False


@contextlib.contextmanager
def offline_mode(enabled: bool = True) -> Iterator[None]:
    if not enabled:
        yield
        return
    install()
    try:
        yield
    finally:
        uninstall()


def is_installed() -> bool:
    return _INSTALLED
