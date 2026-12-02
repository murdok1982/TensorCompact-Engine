"""Serialization, integrity, path safety and format refusal (AC-110..AC-117)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from tensorcompact.core.errors import (
    IntegrityError,
    ManifestSchemaError,
    UnsafePathError,
    UnsupportedFormatError,
)
from tensorcompact.core.io import resolve_within
from tensorcompact.serialization.loader import (
    _read_manifest,
    load_compressed_model,
    verify_model_integrity,
)


@pytest.mark.integration
def test_roundtrip_is_bit_identical(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, _ = compressed_artifact
    first = load_compressed_model(artifact)
    second = load_compressed_model(artifact)
    for name in first.layer_names():
        a, b = first.materialise(name), second.materialise(name)
        for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
            assert torch_equal(pa, pb)


def torch_equal(a, b) -> bool:  # type: ignore[no-untyped-def]
    import torch

    return bool(torch.equal(a.detach(), b.detach()))


@pytest.mark.security
def test_verify_detects_tampered_tensor(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, _ = compressed_artifact
    tampered = artifact.parent / "tampered"
    shutil.copytree(artifact, tampered)
    path = tampered / "tensors.safetensors"
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(bytes(data))

    with pytest.raises(IntegrityError) as excinfo:
        load_compressed_model(tampered)
    assert "sha256" in str(excinfo.value).lower() or "integrity" in str(excinfo.value).lower()


@pytest.mark.security
def test_missing_key_rejected(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, _ = compressed_artifact
    manifest_path = artifact / "manifest.json"
    data = json.loads(manifest_path.read_text())
    del data["model_architecture"]
    manifest_path.write_text(json.dumps(data))
    with pytest.raises(ManifestSchemaError):
        load_compressed_model(artifact, verify=False)


@pytest.mark.security
def test_unexpected_key_rejected(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, _ = compressed_artifact
    manifest_path = artifact / "manifest.json"
    data = json.loads(manifest_path.read_text())
    data["surprise"] = True
    manifest_path.write_text(json.dumps(data))
    with pytest.raises(ManifestSchemaError):
        load_compressed_model(artifact, verify=False)


@pytest.mark.security
def test_traversal_rejected(tmp_path: Path) -> None:
    with pytest.raises(UnsafePathError):
        resolve_within(tmp_path, "../outside.safetensors")
    with pytest.raises(UnsafePathError):
        resolve_within(tmp_path, "/etc/passwd")
    with pytest.raises(UnsafePathError):
        resolve_within(tmp_path, "a\x00b")


@pytest.mark.security
def test_symlink_escape_rejected(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    link = root / "link.txt"
    link.symlink_to(outside)
    with pytest.raises(UnsafePathError):
        resolve_within(root, "link.txt")


@pytest.mark.security
def test_pickle_artifact_refused(tmp_path: Path) -> None:
    artifact = tmp_path / "legacy"
    artifact.mkdir()
    (artifact / "pytorch_model.bin").write_bytes(b"not really pickle")
    with pytest.raises(UnsupportedFormatError) as excinfo:
        load_compressed_model(artifact)
    assert "pickle" in str(excinfo.value).lower()


@pytest.mark.security
def test_executable_entry_refused(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, _ = compressed_artifact
    (artifact / "evil.so").write_bytes(b"\x7fELF")
    with pytest.raises(UnsupportedFormatError):
        load_compressed_model(artifact)


@pytest.mark.security
def test_verify_model_integrity_reports(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, _ = compressed_artifact
    report = verify_model_integrity(artifact)
    assert report.verified
    assert report.files_checked == 1
    assert report.total_bytes > 0


@pytest.mark.unit
def test_manifest_requires_valid_sha(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, _ = compressed_artifact
    manifest_path = artifact / "manifest.json"
    data = json.loads(manifest_path.read_text())
    data["tensor_files"]["tensors.safetensors"]["sha256"] = "zz"
    manifest_path.write_text(json.dumps(data))
    with pytest.raises(ManifestSchemaError):
        _read_manifest(artifact)


@pytest.mark.unit
def test_unknown_format_version_refused(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, _ = compressed_artifact
    manifest_path = artifact / "manifest.json"
    data = json.loads(manifest_path.read_text())
    data["format_version"] = "9.9"
    manifest_path.write_text(json.dumps(data))
    from tensorcompact.core.errors import FormatVersionError

    with pytest.raises((FormatVersionError, ManifestSchemaError)):
        _read_manifest(artifact)


def _dense_layer(data: dict) -> str:
    for name, record in data["layers"].items():
        if record["kind"] == "dense":
            return name
    raise AssertionError("fixture has no dense layer")


@pytest.mark.security
def test_oversized_declared_dimensions_rejected_before_allocation(  # type: ignore[no-untyped-def]
    compressed_artifact,
) -> None:
    """VULN-004: a 16x16 weight cannot declare itself 60 000x60 000."""
    artifact, _ = compressed_artifact
    manifest_path = artifact / "manifest.json"
    data = json.loads(manifest_path.read_text())
    name = _dense_layer(data)
    data["layers"][name]["in_features"] = 60_000
    data["layers"][name]["out_features"] = 60_000
    data["tensor_shapes"].pop(f"{name}.weight", None)
    manifest_path.write_text(json.dumps(data))

    with pytest.raises(ManifestSchemaError) as excinfo:
        load_compressed_model(artifact, verify=False)
    assert "disagree" in str(excinfo.value).lower()
    problems = excinfo.value.context.get("problems", [])
    assert any("budget" in str(problem) or "weight shape" in str(problem) for problem in problems)


@pytest.mark.security
def test_has_bias_mismatch_rejected(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    """VULN-005: a declared bias without a stored tensor would be random."""
    artifact, _ = compressed_artifact
    manifest_path = artifact / "manifest.json"
    data = json.loads(manifest_path.read_text())
    name = _dense_layer(data)
    record = data["layers"][name]
    bias_name = f"{name}.bias"
    if record["has_bias"]:
        record["has_bias"] = False
        record["tensors"] = [tensor for tensor in record["tensors"] if tensor != bias_name]
        data["tensor_shapes"].pop(bias_name, None)
    else:
        record["has_bias"] = True
        record["tensors"].append(bias_name)
        data["tensor_shapes"][bias_name] = [record["out_features"]]
    manifest_path.write_text(json.dumps(data))

    with pytest.raises(ManifestSchemaError) as excinfo:
        load_compressed_model(artifact, verify=False)
    problems = " ".join(str(problem) for problem in excinfo.value.context.get("problems", []))
    assert "has_bias" in problems or "bias" in problems


@pytest.mark.security
def test_extra_tensor_names_rejected(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    """VULN-012: record.tensors must describe exactly the stored set."""
    artifact, _ = compressed_artifact
    manifest_path = artifact / "manifest.json"
    data = json.loads(manifest_path.read_text())
    name = _dense_layer(data)
    data["layers"][name]["tensors"].append(f"{name}.ghost")
    data["tensor_shapes"][f"{name}.ghost"] = [1]
    manifest_path.write_text(json.dumps(data))

    with pytest.raises(ManifestSchemaError) as excinfo:
        load_compressed_model(artifact, verify=False)
    assert "record.tensors" in str(excinfo.value) or "disagree" in str(excinfo.value)


@pytest.mark.security
def test_dunder_layer_name_rejected(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    """VULN-008: layer names are walked with getattr/add_module."""
    artifact, _ = compressed_artifact
    manifest_path = artifact / "manifest.json"
    data = json.loads(manifest_path.read_text())
    name = _dense_layer(data)
    data["layers"][f"{name}.__class__"] = data["layers"].pop(name)
    manifest_path.write_text(json.dumps(data))

    with pytest.raises(ManifestSchemaError):
        load_compressed_model(artifact, verify=False)


@pytest.mark.security
@pytest.mark.parametrize("component", ["training", "forward", "_modules", "training.weight"])
def test_reserved_module_attribute_name_rejected(  # type: ignore[no-untyped-def]
    compressed_artifact,
    component: str,
) -> None:
    """VULN-008: names colliding with nn.Module instance attributes are refused."""
    artifact, _ = compressed_artifact
    manifest_path = artifact / "manifest.json"
    data = json.loads(manifest_path.read_text())
    name = _dense_layer(data)
    new_name = f"{component}.{name}"
    record = data["layers"].pop(name)
    old_prefix, new_prefix = f"{name}.", f"{new_name}."
    record["tensors"] = [
        new_prefix + tensor[len(old_prefix) :] if tensor.startswith(old_prefix) else tensor
        for tensor in record["tensors"]
    ]
    data["tensor_shapes"] = {
        (new_prefix + key[len(old_prefix) :] if key.startswith(old_prefix) else key): value
        for key, value in data["tensor_shapes"].items()
    }
    data["layers"][new_name] = record
    for section in ("padding_metadata", "rank_configuration"):
        if name in data.get(section, {}):
            data[section][new_name] = data[section].pop(name)
    manifest_path.write_text(json.dumps(data))

    with pytest.raises(ManifestSchemaError) as excinfo:
        load_compressed_model(artifact, verify=False)
    assert "collides with nn.Module" in str(excinfo.value), str(excinfo.value)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("in_factors", [2, 2, 1]),
        ("in_factors", [0, 4]),
        ("padded_out", 8),
    ],
)
def test_padding_metadata_is_range_validated(field: str, value: object) -> None:
    """VULN-016: malformed padding factors must not reach zip(strict=True)."""
    from pydantic import ValidationError

    from tensorcompact.serialization.manifest import PaddingRecord

    payload: dict = {
        "logical_in": 4,
        "logical_out": 4,
        "padded_in": 4,
        "padded_out": 4,
        "in_factors": [2, 2],
        "out_factors": [2, 2],
    }
    payload[field] = value
    with pytest.raises(ValidationError):
        PaddingRecord(**payload)


@pytest.mark.security
def test_deeply_nested_json_rejected(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    """VULN-010: RecursionError must become a typed manifest error."""
    artifact, _ = compressed_artifact
    manifest_path = artifact / "manifest.json"
    manifest_path.write_text("[" * 20_000 + "]" * 20_000)
    with pytest.raises(ManifestSchemaError):
        load_compressed_model(artifact, verify=False)


@pytest.mark.security
def test_non_finite_quantization_scales_rejected() -> None:
    """VULN-006: NaN scales would poison every dequantized weight."""
    from tensorcompact.serialization.loader import _check_quantization
    from tensorcompact.serialization.manifest import LayerRecord, Manifest, QuantRecord

    manifest = Manifest(
        model_architecture="synthetic",
        layers={
            "0": LayerRecord(
                kind="quantized",
                tensors=["0.q", "0.scales", "0.zeros"],
                in_features=16,
                out_features=16,
            )
        },
        quantization={"0": QuantRecord(bits=8, scheme="affine", group_size=16)},
    )
    tensors = {
        "0.q": __import__("torch").zeros((16, 16), dtype=__import__("torch").uint8),
        "0.scales": __import__("torch").tensor([float("nan")] * 16),
        "0.zeros": __import__("torch").zeros(16),
    }
    with pytest.raises(ManifestSchemaError) as excinfo:
        _check_quantization(manifest, tensors)
    problems = " ".join(str(problem) for problem in excinfo.value.context.get("problems", []))
    assert "nan" in problems.lower() or "finite" in problems.lower()


@pytest.mark.unit
def test_symmetric_quantization_rejects_non_finite() -> None:
    """VULN-013: symmetric path must fail closed on NaN/Inf like the affine path."""
    import torch

    from tensorcompact.core.errors import NumericalError
    from tensorcompact.quantizer.group_quantization import quantize_symmetric

    weight = torch.ones(16, 16)
    weight[0, 0] = float("nan")
    with pytest.raises(NumericalError):
        quantize_symmetric(weight, bits=8, group_size=16)


@pytest.mark.security
def test_manifest_error_names_the_json_pointer(compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    """AC-111: a schema violation names the offending pointer."""
    artifact, _ = compressed_artifact
    manifest_path = artifact / "manifest.json"
    data = json.loads(manifest_path.read_text())
    dense = _dense_layer(data)
    data["layers"][dense]["kind"] = "bogus"
    manifest_path.write_text(json.dumps(data))

    with pytest.raises(ManifestSchemaError) as excinfo:
        load_compressed_model(artifact, verify=False)
    assert "/layers/" in str(excinfo.value)
