"""Config strictness, error taxonomy and serialisation (AC-001..AC-004)."""

from __future__ import annotations

import pytest

from tensorcompact.core.config import CompressionConfig, ModelSpec, dump_config, load_config
from tensorcompact.core.errors import ConfigValidationError, TensorCompactError
from tensorcompact.core.types import Backend, RankPolicy


@pytest.mark.unit
def test_yaml_roundtrip_is_byte_stable(tmp_path):  # type: ignore[no-untyped-def]
    cfg = CompressionConfig(model=ModelSpec(path=tmp_path))
    first = dump_config(cfg)
    path = tmp_path / "config.yaml"
    path.write_text(first, encoding="utf-8")
    again = load_config(path, CompressionConfig)
    assert again.model_dump() == cfg.model_dump()
    assert dump_config(again) == first


@pytest.mark.unit
def test_unknown_key_rejected(tmp_path):  # type: ignore[no-untyped-def]
    path = tmp_path / "bad.yaml"
    path.write_text(f"model:\n  path: {tmp_path}\nexperimental_magic: 1\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError) as excinfo:
        load_config(path, CompressionConfig)
    assert "/experimental_magic" in str(excinfo.value)


@pytest.mark.unit
def test_defaults_are_valid_and_typed(tmp_path):  # type: ignore[no-untyped-def]
    cfg = CompressionConfig(model=ModelSpec(path=tmp_path))
    assert cfg.rank.policy is RankPolicy.ENERGY
    assert cfg.backend is Backend.AUTO
    assert cfg.offline is True


@pytest.mark.unit
def test_alignment_must_be_power_of_two(tmp_path):  # type: ignore[no-untyped-def]
    with pytest.raises(Exception):
        CompressionConfig.model_validate(
            {"model": {"path": str(tmp_path)}, "tensorization": {"alignment": 3}}
        )


@pytest.mark.unit
def test_error_taxonomy_has_codes_and_exit_codes() -> None:
    from tensorcompact.core import errors

    classes = [
        obj
        for name, obj in vars(errors).items()
        if isinstance(obj, type)
        and issubclass(obj, TensorCompactError)
        and obj is not TensorCompactError
    ]
    assert len(classes) >= 20
    for cls in classes:
        assert cls.code.startswith("E")
        assert isinstance(cls.exit_code, int)
        instance = cls("boom")
        assert instance.hint
        payload = instance.to_dict()
        assert payload["code"] == cls.code
        assert payload["exit_code"] == cls.exit_code


@pytest.mark.unit
def test_exit_codes_match_spec() -> None:
    from tensorcompact.core.errors import (
        InfeasiblePlanError,
        IntegrityError,
        NumericalError,
        UnsupportedArchitectureError,
    )

    assert IntegrityError("x").exit_code == 3
    assert InfeasiblePlanError("x").exit_code == 4
    assert UnsupportedArchitectureError("x").exit_code == 5
    assert NumericalError("x").exit_code == 6
