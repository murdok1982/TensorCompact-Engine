"""Temporary and artifact files are owner-only (AC-187)."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from tensorcompact.core.io import AtomicDirectory, atomic_write_bytes, private_tmpdir


@pytest.mark.security
def test_atomic_write_is_owner_only(tmp_path: Path) -> None:
    target = tmp_path / "artifact.json"
    atomic_write_bytes(target, b"{}")
    mode = stat.S_IMODE(os.stat(target).st_mode)
    assert mode == 0o600


@pytest.mark.security
def test_private_tmpdir_is_owner_only(tmp_path: Path) -> None:
    with private_tmpdir(tmp_path) as workspace:
        mode = stat.S_IMODE(os.stat(workspace).st_mode)
        assert mode == 0o700


@pytest.mark.security
def test_atomic_directory_staging_is_owner_only(tmp_path: Path) -> None:
    target = tmp_path / "artifact"
    with AtomicDirectory(target) as staging:
        mode = stat.S_IMODE(os.stat(staging).st_mode)
        assert mode == 0o700
