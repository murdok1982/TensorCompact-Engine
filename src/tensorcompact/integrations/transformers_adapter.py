"""Hugging Face loading, offline and fail-closed (SECURITY_AUDIT §2.2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tensorcompact.core.errors import ModelNotFoundError, UnsupportedFormatError
from tensorcompact.integrations.tokenizer import vocabulary_from_dir

BLOCKED_CONFIG_KEYS = ("auto_map",)


def validate_model_dir(path: Path) -> dict[str, Any]:
    """Checks that do not import ``transformers`` at all."""
    if not path.exists() or not path.is_dir():
        raise ModelNotFoundError(
            f"model directory not found: {path}",
            hint="Pass --model with a local directory containing config.json.",
        )
    config_path = path / "config.json"
    if not config_path.is_file():
        raise ModelNotFoundError(f"{path} has no config.json")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelNotFoundError(f"{config_path} is not valid JSON") from exc

    for key in BLOCKED_CONFIG_KEYS:
        if key in config:
            raise UnsupportedFormatError(
                f"{config_path} declares '{key}', which would execute remote code",
                hint="Remote code is never loaded; use a plain local checkpoint.",
                context={"key": key},
            )
    if config.get("trust_remote_code") is True:
        raise UnsupportedFormatError("config.json requests trust_remote_code=True; refused")
    if (path / "pytorch_model.bin").exists() and not any(path.glob("*.safetensors")):
        raise UnsupportedFormatError(
            f"{path} contains only a pickle checkpoint (pytorch_model.bin)",
            hint="Convert it to safetensors; pickle is refused by design (ADR-006).",
        )
    return config


def load_local_model(
    path: Path,
    *,
    dtype: str = "float32",
    device: str = "cpu",
    trust_remote_code: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load model + tokenizer from a local directory. Returns ``(model, tokenizer, config)``."""
    if trust_remote_code:
        raise UnsupportedFormatError(
            "trust_remote_code=True is never supported",
            hint="This is a hard security boundary, not a configuration option.",
        )
    config = validate_model_dir(path)

    import transformers  # local import: optional dependency

    torch_dtype = {
        "float32": "float32",
        "float64": "float64",
        "bfloat16": "bfloat16",
        "float16": "float16",
    }.get(dtype, "float32")

    from typing import Any, cast

    model = transformers.AutoModelForCausalLM.from_pretrained(
        cast(Any, str(path)),
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch_dtype,
    )
    model.eval()
    if device != "cpu":
        model.to(device)
    tokenizer = None
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            cast(Any, str(path)), local_files_only=True, trust_remote_code=False
        )
    except Exception:
        tokenizer = None
    return model, tokenizer, config


def model_metadata(path: Path) -> dict[str, Any]:
    """Files and identity that must survive compression (AC-106)."""
    return {
        "path": str(path),
        "config_sha256": _digest(path / "config.json"),
        "generation_config_sha256": _digest(path / "generation_config.json"),
        "tokenizer_sha256": vocabulary_from_dir(path),
        "has_safetensors": bool(list(path.glob("*.safetensors"))),
        "files": sorted(p.name for p in path.iterdir() if p.is_file()),
    }


def _digest(path: Path) -> str | None:
    from tensorcompact.core.provenance import sha256_file

    return sha256_file(path) if path.is_file() else None
