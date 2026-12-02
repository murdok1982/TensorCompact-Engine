"""Fail-closed artifact loader (SPEC §17, AC-110..AC-117).

Validation order is fixed: executable scan -> manifest schema -> format version
-> path containment -> integrity -> shapes/dtypes -> materialisation. Every step
can only *reject*; none can repair.
"""

from __future__ import annotations

import math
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
from tensorcompact.serialization.manifest import LayerRecord, Manifest, PaddingRecord

CURRENT_VERSION = "1.0"

# A single linear layer larger than this cannot be legitimate: the biggest
# production projections are ~1e8 elements. The cap is enforced from manifest
# metadata before any module is constructed (VULN-004).
MAX_LAYER_ELEMENTS = 1 << 30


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
        if int(record.in_features) * int(record.out_features) > MAX_LAYER_ELEMENTS:
            raise ManifestSchemaError(
                f"layer {name!r} declares {record.in_features}x{record.out_features} elements, "
                f"above the {MAX_LAYER_ELEMENTS} budget",
                hint="Reject the artifact; do not attempt the allocation.",
            )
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
        pointers: list[str] = []
        errors = getattr(exc, "errors", None)
        if callable(errors):
            for error in errors():
                location = "/".join(str(part) for part in error.get("loc", ()))
                pointers.append(f"/{location}" if location else "/")
        pointer_text = f" (pointer(s): {', '.join(pointers)})" if pointers else ""
        raise ManifestSchemaError(
            f"manifest.json does not match schema v{CURRENT_VERSION}{pointer_text}: {exc}",
            hint="Validate against schemas/manifest.v1.schema.json.",
            context={"pointers": pointers},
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
    _check_quantization(manifest, tensors)

    config: dict[str, Any] = dict(manifest.config)
    if (root / "config.json").is_file():
        import contextlib

        with contextlib.suppress(ValueError):
            config = read_json_strict(root / "config.json")

    return LoadedModel(
        root=root, manifest=manifest, tensors=tensors, config=config, integrity=report
    )


def _expected_tensor_names(record: LayerRecord, manifest: Manifest, name: str) -> list[str] | None:
    """Return the exact tensor set a layer record must declare, or None if invalid."""
    if record.kind == "dense":
        expected = [f"{name}.weight"]
    elif record.kind == "quantized":
        expected = [f"{name}.q", f"{name}.scales", f"{name}.zeros"]
    elif record.kind == "mpo":
        padding = manifest.padding_metadata.get(name)
        if padding is None:
            return None
        expected = [f"{name}.core.{k}" for k in range(len(padding.out_factors))]
    else:  # pragma: no cover - Literal already constrains this
        return None
    if record.has_bias:
        expected.append(f"{name}.bias")
    return expected


def _geometry_problems(
    name: str,
    record: LayerRecord,
    manifest: Manifest,
    tensors: dict[str, torch.Tensor],
) -> list[dict[str, Any]]:
    """Bind declared layer geometry to the stored tensors (VULN-004/005/012)."""
    problems: list[dict[str, Any]] = []
    elements = int(record.in_features) * int(record.out_features)
    if elements > MAX_LAYER_ELEMENTS:
        problems.append(
            {
                "layer": name,
                "problem": "layer element budget exceeded",
                "elements": elements,
                "limit": MAX_LAYER_ELEMENTS,
            }
        )

    if record.kind == "dense":
        weight = tensors.get(f"{name}.weight")
        if weight is not None and tuple(weight.shape) != (
            record.out_features,
            record.in_features,
        ):
            problems.append(
                {
                    "layer": name,
                    "problem": "weight shape disagrees with in/out features",
                    "weight": list(weight.shape),
                    "declared": [record.out_features, record.in_features],
                }
            )
    elif record.kind == "mpo":
        padding = manifest.padding_metadata.get(name)
        if padding is None:
            problems.append({"layer": name, "problem": "missing padding metadata"})
        else:
            if (padding.logical_out, padding.logical_in) != (
                record.out_features,
                record.in_features,
            ):
                problems.append(
                    {
                        "layer": name,
                        "problem": "padding logical dims disagree with in/out features",
                        "padding": [padding.logical_out, padding.logical_in],
                        "declared": [record.out_features, record.in_features],
                    }
                )
            padded_elements = math.prod(padding.out_factors) * math.prod(padding.in_factors)
            if padded_elements > MAX_LAYER_ELEMENTS:
                problems.append(
                    {
                        "layer": name,
                        "problem": "padded element budget exceeded",
                        "elements": padded_elements,
                        "limit": MAX_LAYER_ELEMENTS,
                    }
                )
            rank = 1
            for k, (out_factor, in_factor) in enumerate(
                zip(padding.out_factors, padding.in_factors, strict=True)
            ):
                core = tensors.get(f"{name}.core.{k}")
                if core is None:
                    break
                if (
                    core.dim() != 4
                    or int(core.shape[0]) != rank
                    or int(core.shape[1]) != out_factor
                    or int(core.shape[2]) != in_factor
                ):
                    problems.append(
                        {
                            "layer": name,
                            "problem": "core shape disagrees with padding metadata",
                            "core": k,
                            "shape": list(core.shape),
                            "expected_prefix": [rank, out_factor, in_factor],
                        }
                    )
                    break
                rank = int(core.shape[3])
            else:
                if rank != 1:
                    problems.append(
                        {"layer": name, "problem": "last core rank must be 1", "rank": rank}
                    )

    bias_tensor = f"{name}.bias" in tensors
    if record.has_bias != bias_tensor:
        problems.append(
            {
                "layer": name,
                "problem": "has_bias disagrees with the stored tensors",
                "has_bias": record.has_bias,
                "bias_tensor": bias_tensor,
            }
        )
    return problems


def _check_shapes(manifest: Manifest, tensors: dict[str, torch.Tensor]) -> None:
    problems: list[dict[str, Any]] = []
    declared_tensors: set[str] = set()
    for layer_name, record in manifest.layers.items():
        expected = _expected_tensor_names(record, manifest, layer_name)
        if expected is None:
            problems.append(
                {"layer": layer_name, "problem": "cannot derive the declared tensor set"}
            )
        elif set(record.tensors) != set(expected) or len(record.tensors) != len(expected):
            problems.append(
                {
                    "layer": layer_name,
                    "problem": "record.tensors disagrees with the layer kind",
                    "declared": record.tensors,
                    "expected": expected,
                }
            )
            declared_tensors.update(expected)
        else:
            declared_tensors.update(expected)
        problems.extend(_geometry_problems(layer_name, record, manifest, tensors))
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
    extra_tensors = sorted(set(tensors) - declared_tensors)
    if extra_tensors:
        problems.append({"problem": "undeclared tensors", "names": extra_tensors[:10]})
    extra_shapes = sorted(set(manifest.tensor_shapes) - declared_tensors)
    if extra_shapes:
        problems.append(
            {"problem": "tensor_shapes for undeclared tensors", "names": extra_shapes[:10]}
        )
    if problems:
        raise ManifestSchemaError(
            f"{len(problems)} tensor(s) disagree with the manifest",
            hint="Every declared dimension, bias flag and tensor name must match the stored data.",
            context={"problems": problems[:10]},
        )


def _check_quantization(manifest: Manifest, tensors: dict[str, torch.Tensor]) -> None:
    """Cross-check every manifest quantization parameter against the tensors.

    This is AC-134: bits, scheme, group size, zero-point semantics and the
    content digests must all agree with what was stored. Any disagreement is a
    corrupt or hand-crafted artifact, so the loader fails closed.
    """
    declared = manifest.quantization or {}
    quantized = {name for name, record in manifest.layers.items() if record.kind == "quantized"}
    storage_dtypes = {"affine": torch.uint8, "symmetric": torch.int8, "nf4": torch.uint8}
    problems: list[dict[str, Any]] = []

    for name in sorted(quantized):
        record = declared.get(name)
        if record is None:
            problems.append({"layer": name, "problem": "missing quantization record"})
            continue
        q = tensors.get(f"{name}.q")
        scales = tensors.get(f"{name}.scales")
        zeros = tensors.get(f"{name}.zeros")
        if q is None or scales is None or zeros is None:
            problems.append({"layer": name, "problem": "missing quantization tensor"})
            continue

        layer = manifest.layers[name]
        groups = int(scales.numel())
        expected_groups = layer.out_features * (-(-layer.in_features // record.group_size))
        expected_dtype = storage_dtypes[record.scheme]
        if not torch.isfinite(scales).all() or not torch.isfinite(zeros).all():
            problems.append({"layer": name, "problem": "scales/zero-points contain NaN or Inf"})
        if record.bits not in SUPPORTED_BITS:
            problems.append({"layer": name, "problem": f"unsupported bits {record.bits}"})
        if q.dim() != 2:
            problems.append({"layer": name, "problem": f"q must be 2-D, got {q.dim()}-D"})
        if q.dtype != expected_dtype:
            problems.append(
                {
                    "layer": name,
                    "problem": "q dtype",
                    "expected": str(expected_dtype),
                    "actual": str(q.dtype),
                }
            )
        if int(q.numel()) != groups * record.group_size:
            problems.append(
                {
                    "layer": name,
                    "problem": "q/group size",
                    "q_elements": int(q.numel()),
                    "groups": groups,
                    "group_size": record.group_size,
                }
            )
        if groups != expected_groups:
            problems.append(
                {
                    "layer": name,
                    "problem": "group count",
                    "expected": expected_groups,
                    "actual": groups,
                }
            )
        if scales.dim() != 1 or int(scales.numel()) != groups:
            problems.append(
                {
                    "layer": name,
                    "problem": "scales shape",
                    "shape": list(scales.shape),
                    "groups": groups,
                }
            )
        if zeros.dim() not in (1, 2) or int(zeros.numel()) != groups:
            # Affine zero-points are stored as ``(groups, 1)``, scales as ``(groups,)``.
            problems.append(
                {
                    "layer": name,
                    "problem": "zeros shape",
                    "shape": list(zeros.shape),
                    "groups": groups,
                }
            )
        if q.numel():
            if record.scheme == "symmetric":
                limit = 2 ** (record.bits - 1) - 1
                if int(q.max()) > limit or int(q.min()) < -limit - 1:
                    problems.append(
                        {
                            "layer": name,
                            "problem": "integer range",
                            "limit": limit,
                            "min": int(q.min()),
                            "max": int(q.max()),
                        }
                    )
            else:
                limit = 2**record.bits - 1
                if int(q.max()) > limit:
                    problems.append(
                        {
                            "layer": name,
                            "problem": "integer range",
                            "limit": limit,
                            "max": int(q.max()),
                        }
                    )
        if record.scheme in ("symmetric", "nf4") and zeros.numel() and bool(zeros.abs().max() > 0):
            problems.append(
                {"layer": name, "problem": f"{record.scheme} requires zero zero-points"}
            )
        if not record.scales_sha256:
            problems.append({"layer": name, "problem": "missing scales_sha256"})
        elif sha256_tensor(scales) != record.scales_sha256:
            problems.append({"layer": name, "problem": "scales_sha256 mismatch"})
        if not record.zero_points_sha256:
            problems.append({"layer": name, "problem": "missing zero_points_sha256"})
        elif sha256_tensor(zeros) != record.zero_points_sha256:
            problems.append({"layer": name, "problem": "zero_points_sha256 mismatch"})
        if record.backend not in backends:
            problems.append({"layer": name, "problem": f"unknown backend {record.backend!r}"})
        else:
            available, reason = backends.get(record.backend).available()
            if not available:
                problems.append(
                    {
                        "layer": name,
                        "problem": "declared backend is unavailable on this host",
                        "backend": record.backend,
                        "reason": reason,
                    }
                )

    for name in sorted(set(declared) - quantized):
        problems.append({"layer": name, "problem": "record for a non-quantized layer"})

    if problems:
        raise ManifestSchemaError(
            f"{len(problems)} quantization parameter(s) disagree with the stored tensors",
            hint="Re-quantize and re-save the artifact; do not edit manifest.json by hand.",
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
