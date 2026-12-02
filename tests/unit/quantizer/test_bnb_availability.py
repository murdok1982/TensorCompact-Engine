"""bitsandbytes availability is reported honestly and never faked (AC-133)."""

from __future__ import annotations

import pytest

from tensorcompact.core.errors import BackendUnavailableError
from tensorcompact.quantizer.quantization_registry import capabilities, resolve


@pytest.mark.unit
def test_bitsandbytes_absent_uses_labelled_reference_fallback() -> None:
    if capabilities()["bitsandbytes"]["available"]:  # pragma: no cover - optional dep installed
        backend, _fallback, reason = resolve("bitsandbytes", strict=False)
        assert backend.name == "bitsandbytes"
        assert reason is None
        return
    backend, fallback, reason = resolve("bitsandbytes", strict=False)
    assert backend.name == "torch_reference"
    assert fallback is True
    assert reason == "bitsandbytes_not_installed"


@pytest.mark.unit
def test_bitsandbytes_strict_mode_raises_when_absent() -> None:
    if capabilities()["bitsandbytes"]["available"]:  # pragma: no cover
        pytest.skip("bitsandbytes is installed")
    with pytest.raises(BackendUnavailableError):
        resolve("bitsandbytes", strict=True)
