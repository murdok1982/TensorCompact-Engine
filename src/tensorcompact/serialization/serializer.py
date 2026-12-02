"""Artifact writer: safetensors + manifest, written atomically (SPEC §7.4)."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeGuard

import torch
from safetensors.torch import save_file

from tensorcompact.core.io import AtomicDirectory, atomic_write_json
from tensorcompact.core.provenance import (
    environment_fingerprint,
    sha256_bytes,
    sha256_tensor,
    sha256_tensors,
)
from tensorcompact.math.mpo_linear import MPOLinear
from tensorcompact.quantizer.hybrid_quant import QuantizedLinear
from tensorcompact.serialization.manifest import (
    LayerRecord,
    Manifest,
    PaddingRecord,
    PrecisionRecord,
    Provenance,
    QuantRecord,
    RankRecord,
    TensorFile,
)

TENSOR_FILE = "tensors.safetensors"
MANIFEST_FILE = "manifest.json"
CONFIG_FILE = "config.json"
METADATA_FILES = (
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
)


def _is_mpo(module: torch.nn.Module) -> TypeGuard[MPOLinear]:
    return isinstance(module, MPOLinear)


def _is_quantized(module: torch.nn.Module) -> TypeGuard[QuantizedLinear]:
    return isinstance(module, QuantizedLinear)


def _quant_record(module: QuantizedLinear) -> QuantRecord:
    """Describe a quantized layer with content anchors for its side buffers."""
    return QuantRecord.model_validate(
        {
            "bits": module.qt.bits,
            "scheme": module.qt.scheme,
            "group_size": module.qt.group_size,
            "scales_sha256": sha256_tensor(module.scales),
            "zero_points_sha256": sha256_tensor(module.zeros),
            "backend": module.backend_name,
            "reference_fallback": module.reference_fallback,
        }
    )


def collect_tensors(
    model: torch.nn.Module,
) -> tuple[dict[str, torch.Tensor], dict[str, LayerRecord], dict[str, QuantRecord]]:
    """Flatten a model into ``{name: tensor}``, layer records and quant records."""
    tensors: dict[str, torch.Tensor] = {}
    layers: dict[str, LayerRecord] = {}
    quantization: dict[str, QuantRecord] = {}
    for name, module in model.named_modules():
        if not name:
            continue
        if _is_mpo(module):
            names: list[str] = []
            for k, core in enumerate(module.cores):
                key = f"{name}.core.{k}"
                tensors[key] = core.detach().contiguous().cpu()
                names.append(key)
            has_bias = module.bias is not None
            if has_bias:
                key = f"{name}.bias"
                tensors[key] = module.bias.detach().contiguous().cpu()
                names.append(key)
            layers[name] = LayerRecord(
                kind="mpo",
                tensors=names,
                in_features=module.in_features,
                out_features=module.out_features,
                has_bias=has_bias,
                order=module.shape.order,
                method=module.method,
            )
        elif _is_quantized(module):
            names = [f"{name}.q", f"{name}.scales", f"{name}.zeros"]
            tensors[names[0]] = module.q.detach().contiguous().cpu()
            tensors[names[1]] = module.scales.detach().contiguous().cpu()
            tensors[names[2]] = module.zeros.detach().contiguous().cpu()
            has_bias = module.bias is not None
            if has_bias:
                key = f"{name}.bias"
                tensors[key] = module.bias.detach().contiguous().cpu()
                names.append(key)
            layers[name] = LayerRecord(
                kind="quantized",
                tensors=names,
                in_features=module.in_features,
                out_features=module.out_features,
                has_bias=has_bias,
                method=module.qt.scheme,
            )
            quantization[name] = _quant_record(module)
        elif isinstance(module, torch.nn.Linear):
            names = [f"{name}.weight"]
            tensors[f"{name}.weight"] = module.weight.detach().contiguous().cpu()
            has_bias = module.bias is not None
            if has_bias:
                tensors[f"{name}.bias"] = module.bias.detach().contiguous().cpu()
                names.append(f"{name}.bias")
            layers[name] = LayerRecord(
                kind="dense",
                tensors=names,
                in_features=int(module.in_features),
                out_features=int(module.out_features),
                has_bias=has_bias,
            )
    return tensors, layers, quantization


def _storage_label(module: torch.nn.Module) -> str:
    if _is_quantized(module):
        return "nf4" if module.qt.scheme == "nf4" else f"int{module.qt.bits}"
    return "bf16" if _is_mpo(module) else "fp32"


def build_manifest(
    model: torch.nn.Module,
    *,
    model_architecture: str,
    config: dict[str, Any] | None = None,
    source_model_hash: str = "",
    metadata: dict[str, Any] | None = None,
    seed: int = 0,
) -> tuple[Manifest, dict[str, torch.Tensor]]:
    tensors, layers, quantization = collect_tensors(model)

    manifest = Manifest(
        model_architecture=model_architecture,
        source_model_hash=source_model_hash or sha256_tensors(tensors.values()),
        layers=layers,
        tensor_shapes={name: list(t.shape) for name, t in tensors.items()},
        precision_policy={
            name: PrecisionRecord(storage=_storage_label(module))
            for name, module in model.named_modules()
            if name and isinstance(module, (torch.nn.Linear, MPOLinear, QuantizedLinear))
        },
        quantization=quantization or None,
        software_versions={
            k: str(v) for k, v in environment_fingerprint().items() if isinstance(v, (str, int))
        },
        provenance=Provenance(
            created_at=datetime.now(UTC).isoformat(),
            seed=seed,
            source_model_hash=source_model_hash,
        ),
        config=config or {},
        metadata=metadata or {},
    )

    for name, module in model.named_modules():
        if _is_mpo(module):
            shape = module.shape
            manifest.padding_metadata[name] = PaddingRecord(
                logical_in=shape.logical_in,
                logical_out=shape.logical_out,
                padded_in=shape.padded_in,
                padded_out=shape.padded_out,
                in_factors=list(shape.in_factors),
                out_factors=list(shape.out_factors),
                overhead=shape.padding_overhead,
            )
            manifest.rank_configuration[name] = RankRecord(ranks=list(module.ranks))
    return manifest, tensors


def save_compressed_model(
    model: torch.nn.Module,
    out: Path,
    *,
    manifest: Manifest | None = None,
    config: dict[str, Any] | None = None,
    model_architecture: str = "synthetic",
    seed: int = 0,
    source_dir: Path | None = None,
) -> Manifest:
    """Write ``out/{tensors.safetensors, manifest.json, config.json}`` atomically."""
    if manifest is None:
        manifest, tensors = build_manifest(
            model, model_architecture=model_architecture, config=config, seed=seed
        )
    else:
        tensors, _layers, quantization = collect_tensors(model)
        if quantization:
            manifest.quantization = quantization

    with AtomicDirectory(out) as staging:
        tensor_path = staging / TENSOR_FILE
        save_file(dict(tensors), str(tensor_path))
        digest = sha256_bytes(tensor_path.read_bytes())
        manifest.tensor_files = {
            TENSOR_FILE: TensorFile(sha256=digest, bytes=tensor_path.stat().st_size)
        }
        atomic_write_json(staging / MANIFEST_FILE, manifest.model_dump(mode="json"))
        if config:
            (staging / CONFIG_FILE).write_text(json.dumps(config, indent=2, sort_keys=True))
        if source_dir is not None:
            for filename in METADATA_FILES:
                candidate = source_dir / filename
                if candidate.is_file():
                    shutil.copyfile(candidate, staging / filename)
    return manifest


def write_schema(path: Path) -> None:
    from tensorcompact.serialization.manifest import json_schema

    atomic_write_json(path, json_schema())
