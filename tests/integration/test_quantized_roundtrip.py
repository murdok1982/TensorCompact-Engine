"""AC-134: a quantized artifact round-trips and its metadata is re-validated.

The manifest is the authority for quantization: every bit width, scheme, group
size, zero-point convention and content digest is cross-checked against the
stored tensors when the artifact is loaded. Tampering with any parameter must
fail closed, never silently dequantize with the wrong scale.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tensorcompact.core.config import QuantPolicy
from tensorcompact.core.errors import ManifestSchemaError
from tensorcompact.core.provenance import sha256_tensor
from tensorcompact.quantizer.hybrid_quant import QuantizedLinear, apply_policy
from tensorcompact.serialization.loader import load_compressed_model
from tensorcompact.serialization.serializer import save_compressed_model


def _build_model() -> torch.nn.Sequential:
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(16, 16, bias=True),
        torch.nn.ReLU(),
        torch.nn.Linear(16, 8, bias=False),
    )


@pytest.fixture
def quantized_artifact(tmp_path: Path) -> tuple[Path, QuantizedLinear, QuantizedLinear]:
    model = _build_model()
    result = apply_policy(model, QuantPolicy(dense_default="int8", group_size=16))
    assert result.converted == ["0:int8", "2:int8"], result.converted
    artifact = tmp_path / "quantized"
    save_compressed_model(
        model,
        artifact,
        model_architecture="synthetic",
        config={"model_type": "synthetic", "hidden_size": 16},
    )
    layer0 = model[0]
    layer2 = model[2]
    assert isinstance(layer0, QuantizedLinear)
    assert isinstance(layer2, QuantizedLinear)
    return artifact, layer0, layer2


@pytest.mark.integration
def test_quantized_artifact_roundtrip(quantized_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, original0, original2 = quantized_artifact
    raw = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    assert raw["quantization"] is not None
    assert set(raw["quantization"]) == {"0", "2"}

    loaded = load_compressed_model(artifact)
    assert loaded.manifest.quantized is True
    assert {
        name for name, layer in loaded.manifest.layers.items() if layer.kind == "quantized"
    } == {
        "0",
        "2",
    }
    assert loaded.stats()["quantized_layers"] == 2

    quantization = loaded.manifest.quantization
    assert quantization is not None
    for name, original in (("0", original0), ("2", original2)):
        record = quantization[name]
        assert record.bits == 8
        assert record.scheme == "affine"
        assert record.group_size == 16
        assert record.backend == "torch_reference"
        assert record.reference_fallback is True

        q = loaded.tensors[f"{name}.q"]
        scales = loaded.tensors[f"{name}.scales"]
        zeros = loaded.tensors[f"{name}.zeros"]
        assert q.dtype == torch.uint8
        groups = int(scales.numel())
        assert int(q.numel()) == groups * record.group_size
        assert groups == loaded.manifest.layers[name].out_features * (
            -(-loaded.manifest.layers[name].in_features // record.group_size)
        )
        assert sha256_tensor(scales) == record.scales_sha256
        assert sha256_tensor(zeros) == record.zero_points_sha256

        restored = loaded.materialise(name)
        assert isinstance(restored, QuantizedLinear)
        assert torch.equal(restored.dense_weight(), original.dense_weight())
        probe = torch.randn(4, 16)
        assert torch.allclose(restored(probe), original(probe), atol=1e-6, rtol=0)

    layer2 = loaded.materialise("2")
    assert isinstance(layer2, QuantizedLinear)
    assert layer2.bias is None


@pytest.mark.integration
def test_non_quantized_artifact_declares_no_quantization(tmp_path: Path) -> None:
    model = _build_model()
    artifact = tmp_path / "dense"
    save_compressed_model(model, artifact, model_architecture="synthetic")
    raw = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    assert raw["quantization"] is None
    loaded = load_compressed_model(artifact)
    assert loaded.manifest.quantized is False


@pytest.mark.integration
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("bits", 7),
        ("group_size", 32),
        ("scheme", "symmetric"),
        ("scales_sha256", "0" * 64),
        ("zero_points_sha256", "0" * 64),
        ("backend", "no_such_backend"),
    ],
)
def test_tampered_quantization_parameter_fails_closed(
    quantized_artifact: tuple[Path, QuantizedLinear, QuantizedLinear],
    field: str,
    value: object,
) -> None:
    artifact, _original0, _original2 = quantized_artifact
    manifest_path = artifact / "manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["quantization"]["0"][field] = value
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ManifestSchemaError) as excinfo:
        load_compressed_model(artifact)
    assert "quantization" in str(excinfo.value).lower()


@pytest.mark.integration
def test_missing_quantization_record_fails_closed(quantized_artifact) -> None:  # type: ignore[no-untyped-def]
    artifact, _original0, _original2 = quantized_artifact
    manifest_path = artifact / "manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    del raw["quantization"]["0"]
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ManifestSchemaError) as excinfo:
        load_compressed_model(artifact)
    assert "quantization" in str(excinfo.value).lower()


@pytest.mark.integration
def test_cli_quantize_writes_loadable_artifact(tmp_path: Path, compressed_artifact) -> None:  # type: ignore[no-untyped-def]
    from typer.testing import CliRunner

    from tensorcompact.cli import app

    artifact, _result = compressed_artifact
    out = tmp_path / "quantized"
    invocation = CliRunner().invoke(
        app,
        [
            "quantize",
            "--model",
            str(artifact),
            "--out",
            str(out),
            "--precision",
            "int8",
        ],
    )
    assert invocation.exit_code == 0, invocation.output
    payload = json.loads(invocation.output)
    assert payload["quantized_layers"] >= 1
    assert out.is_dir()

    loaded = load_compressed_model(out)
    assert loaded.manifest.quantized is True
    assert loaded.stats()["quantized_layers"] == payload["quantized_layers"]
    converted = {entry.split(":", 1)[0] for entry in payload["converted"]}
    assert converted
    for name in converted:
        assert isinstance(loaded.materialise(name), QuantizedLinear)
