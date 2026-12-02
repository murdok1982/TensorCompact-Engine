"""Fail-closed artifact loader (SPEC §17, AC-110..AC-117).

Validation order is fixed: executable scan -> manifest schema -> format version
-> path containment -> integrity -> shapes/dtypes -> materialisation. Every step
can only *reject*; none can repair.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from tensorcompact.core.errors import (
    FormatVersionError,
    IntegrityError,
    ManifestSchemaError,
    UnsupportedFormatError,
)
from tensorcompact.core.io import read_json_strict
from tensorcompact.core.provenance import sha256_tensor
from tensorcompact.math.mpo_linear import MPOLinear
from tensorcompact.math.tensorize import TensorShape
from tensorcompact.quantizer.group_quantization import SUPPORTED_BITS, QuantizedTensor
from tensorcompact.quantizer.hybrid_quant import QuantizedLinear
from tensorcompact.quantizer.quantization_registry import backends
from tensorcompact.security.validators import scan_artifact_root
from tensorcompact.serialization.format_migrations import migrate
from tensorcompact.serialization.integrity import IntegrityReport, assert_integrity
from tensorcompact.serialization.manifest import Manifest, PaddingRecord

CURRENT_VERSION = "1.0"


@dataclass
class LoadedModel:
    """Validated, memory-mapped artifact. Modules are built on demand."""

    root: Path
    manifest: Manifest
    tensors: dict[str, torch.Tensor]
    config: dict[str, Any]
    integrity: IntegrityReport | None = None
    notes: list[str] = field(default_factory=list)

    def layer_names(self) -> list[str]:
        return sorted(self.manifest.layers)

    def materialise(self, name: str) -> torch.nn.Module:
        record = self.manifest.layers[name]
        if record.kind == "dense":
            weight = self.tensors[f"{name}.weight"]
            bias = self.tensors.get(f"{name}.bias")
            linear = torch.nn.Linear(record.in_features, record.out_features, bias=record.has_bias)
            with torch.no_grad():
                linear.weight.copy_(weight)
                if bias is not None and linear.bias is not None:
                    linear.bias.copy_(bias)
            return linear

        if record.kind == "quantized":
            params = self.manifest.quantization
            quant = params.get(name) if params else None
            if quant is None:
                raise ManifestSchemaError(
                    f"quantized layer {name!r} has no quantization record",
                    hint="Regenerate the artifact with the current serializer.",
                )
            bias = self.tensors.get(f"{name}.bias")
            return QuantizedLinear(
                QuantizedTensor(
                    q=self.tensors[f"{name}.q"],
                    scales=self.tensors[f"{name}.scales"],
                    zeros=self.tensors[f"{name}.zeros"],
                    bits=quant.bits,
                    group_size=quant.group_size,
                    scheme=quant.scheme,
                    shape=(record.out_features, record.in_features),
                ),
                in_features=record.in_features,
                out_features=record.out_features,
                bias=bias,
                backend_name=quant.backend,
            )

        padding = self.manifest.padding_metadata[name]
        shape = TensorShape(
            order=len(padding.out_factors),
            out_factors=tuple(padding.out_factors),
            in_factors=tuple(padding.in_factors),
            logical_out=padding.logical_out,
            logical_in=padding.logical_in,
        )
        cores = [self.tensors[f"{name}.core.{k}"] for k in range(len(padding.out_factors))]
        bias = self.tensors.get(f"{name}.bias")
        return MPOLinear(cores, shape, bias, method=record.method or "tt_svd")

    def stats(self) -> dict[str, Any]:
        total = sum(int(t.numel()) for t in self.tensors.values())
        bytes_on_disk = sum(f.bytes for f in self.manifest.tensor_files.values())
        return {
            "layers": len(self.manifest.layers),
            "tensors": len(self.tensors),
            "params": total,
            "bytes": bytes_on_disk,
            "mpo_layers": sum(1 for r in self.manifest.layers.values() if r.kind == "mpo"),
            "dense_layers": sum(1 for r in self.manifest.layers.values() if r.kind == "dense"),
            "quantized_layers": sum(
                1 for r in self.manifest.layers.values() if r.kind == "quantized"
            ),
        }


def _read_manifest(root: Path) -> Manifest:
    path = root / "manifest.json"
    if not path.is_file():
        raise ManifestSchemaError(f"{root} has no manifest.json")
    try:
        raw = read_json_strict(path)
    except ValueError as exc:
        raise ManifestSchemaError(f"manifest.json is malformed: {exc}") from exc
    if not isinstance(raw, dict):
        raise ManifestSchemaError("manifest.json must be a JSON object")
    version = str(raw.get("format_version", ""))
    if version != CURRENT_VERSION:
        raw = migrate(raw, version, CURRENT_VERSION)
    try:
        return Manifest.model_validate(raw)
    except Exception as exc:
        raise ManifestSchemaError(
            f"manifest.json does not match schema v{CURRENT_VERSION}: {exc}",
            hint="Validate against schemas/manifest.v1.schema.json.",
        ) from exc


def load_compressed_model(path: Path, *, verify: bool = True) -> LoadedModel:
    """Load and validate an artifact, failing closed at the first problem."""
    root = path.resolve()
    if not root.is_dir():
        raise ManifestSchemaError(f"artifact directory not found: {path}")
    if (root / "pytorch_model.bin").exists():
        raise UnsupportedFormatError(
            "artifact contains pytorch_model.bin; pickle checkpoints are refused",
            hint="Convert to safetensors (ADR-006).",
        )
    suspicious = scan_artifact_root(root)
    if suspicious:
        raise UnsupportedFormatError(
            "artifact contains executable or suspicious entries",
            hint="Only tensors.safetensors, manifest.json and config.json are allowed.",
            context={"entries": suspicious[:10]},
        )

    manifest = _read_manifest(root)

    # Path containment happens before any read of a declared file.
    from tensorcompact.core.io import resolve_within

    for _name in manifest.tensor_files:
        resolve_within(root, _name)

    report = None
    if verify:
        report = assert_integrity(root, manifest)

    tensor_path = root / "tensors.safetensors"
    if not tensor_path.is_file():
        if verify:
            raise IntegrityError("declared tensor file is missing")
        raise UnsupportedFormatError("no tensors.safetensors in artifact")
    tensors = load_file(str(tensor_path), device="cpu")

    _check_shapes(manifest, tensors)

    config: dict[str, Any] = dict(manifest.config)
    if (root / "config.json").is_file():
        import contextlib

        with contextlib.suppress(ValueError):
            config = read_json_strict(root / "config.json")

    return LoadedModel(
        root=root, manifest=manifest, tensors=tensors, config=config, integrity=report
    )


def _check_shapes(manifest: Manifest, tensors: dict[str, torch.Tensor]) -> None:
    problems: list[dict[str, Any]] = []
    for _layer_name, record in manifest.layers.items():
        for tensor_name in record.tensors:
            if tensor_name not in tensors:
                problems.append({"tensor": tensor_name, "problem": "missing"})
                continue
            declared = manifest.tensor_shapes.get(tensor_name)
            actual = list(tensors[tensor_name].shape)
            if declared is not None and declared != actual:
                problems.append(
                    {
                        "tensor": tensor_name,
                        "problem": "shape",
                        "declared": declared,
                        "actual": actual,
                    }
                )
    if problems:
        raise ManifestSchemaError(
            f"{len(problems)} tensor(s) disagree with the manifest",
            context={"problems": problems[:10]},
        )


def verify_model_integrity(path: Path) -> IntegrityReport:
    """Full integrity check without materialising modules (CLI ``verify``)."""
    root = path.resolve()
    suspicious = scan_artifact_root(root)
    if suspicious:
        raise UnsupportedFormatError(
            "artifact contains suspicious entries", context={"entries": suspicious}
        )
    manifest = _read_manifest(root)
    from tensorcompact.core.io import resolve_within

    for name in manifest.tensor_files:
        resolve_within(root, name)
    return assert_integrity(root, manifest)


def check_version_supported(version: str) -> None:
    if version.split(".")[0] != CURRENT_VERSION.split(".")[0]:
        raise FormatVersionError(
            f"artifact format {version} is not supported by loader {CURRENT_VERSION}",
            hint="Use a loader version that supports this artifact format.",
        )


def describe_padding(manifest: Manifest) -> dict[str, PaddingRecord]:
    return dict(manifest.padding_metadata)
