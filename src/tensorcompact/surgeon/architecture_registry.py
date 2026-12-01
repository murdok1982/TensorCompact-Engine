"""Architecture adapter registry (SPEC §9.2).

Name-pattern matching is a *fallback inside* an adapter, never the mechanism the
surgeon relies on. Unknown architectures raise instead of being guessed at.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch

from tensorcompact.core.errors import UnsupportedArchitectureError
from tensorcompact.core.registry import Registry

adapters: Registry[ArchitectureAdapter] = Registry("architecture adapter")

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@runtime_checkable
class ArchitectureAdapter(Protocol):
    """Maps a model onto decoder blocks and eligible projections."""

    name: str

    def detect(self, config: Any) -> bool: ...

    def blocks(self, model: torch.nn.Module) -> list[torch.nn.Module]: ...

    def projections(self, block: torch.nn.Module) -> dict[str, torch.nn.Linear]: ...


class DecoderAdapter:
    """Shared implementation for decoder-only transformer families."""

    name = "decoder"
    model_types: tuple[str, ...] = ()
    block_paths: tuple[str, ...] = (
        "model.layers",
        "transformer.h",
        "layers",
        "model.decoder.layers",
    )

    def detect(self, config: Any) -> bool:
        model_type = getattr(config, "model_type", None) or ""
        architectures = getattr(config, "architectures", None) or [""]
        arch = str(architectures[0] or "")
        return model_type in self.model_types or any(
            token.lower() in arch.lower() for token in self.model_types
        )

    def blocks(self, model: torch.nn.Module) -> list[torch.nn.Module]:
        for path in self.block_paths:
            node: Any = model
            try:
                for part in path.split("."):
                    node = getattr(node, part)
            except AttributeError:
                continue
            if isinstance(node, (torch.nn.ModuleList, list, tuple)):
                return list(node)
        raise UnsupportedArchitectureError(
            f"could not locate decoder blocks in {type(model).__name__}",
            hint="Add an adapter that knows this architecture's block layout.",
            context={"tried": list(self.block_paths)},
        )

    def projections(self, block: torch.nn.Module) -> dict[str, torch.nn.Linear]:
        found: dict[str, torch.nn.Linear] = {}
        for name, module in block.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if leaf in PROJECTIONS and isinstance(module, torch.nn.Linear):
                found[name] = module
        return found

    def eligible(self, name: str) -> bool:
        return name.rsplit(".", 1)[-1] in PROJECTIONS


class LlamaAdapter(DecoderAdapter):
    name = "llama"
    model_types = ("llama",)


class Qwen2Adapter(DecoderAdapter):
    name = "qwen2"
    model_types = ("qwen2", "qwen2_moe", "qwen2_5")


class MistralAdapter(DecoderAdapter):
    name = "mistral"
    model_types = ("mistral",)


class PhiAdapter(DecoderAdapter):
    name = "phi"
    model_types = ("phi", "phi3")


for _adapter in (LlamaAdapter(), Qwen2Adapter(), MistralAdapter(), PhiAdapter()):
    adapters.put(_adapter.name, _adapter)


def resolve_adapter(config: Any) -> ArchitectureAdapter:
    """Return the adapter that claims this config, or raise."""
    for _name, adapter in adapters:
        if adapter.detect(config):
            return adapter
    raise UnsupportedArchitectureError(
        f"no adapter handles model_type={getattr(config, 'model_type', None)!r} "
        f"(class {type(config).__name__})",
        hint="Supported: llama, qwen2, mistral, phi. Add an adapter for anything else.",
        context={"architectures": getattr(config, "architectures", None)},
    )


def attention_layout(config: Any) -> dict[str, Any]:
    """Summarise MHA / GQA / MQA from a config."""
    heads = int(getattr(config, "num_attention_heads", 0) or 0)
    kv_heads = int(getattr(config, "num_key_value_heads", heads) or heads)
    head_dim = int(getattr(config, "head_dim", 0) or 0)
    if not head_dim and heads:
        hidden = int(getattr(config, "hidden_size", 0) or 0)
        head_dim = hidden // heads if heads else 0
    kind = "mha" if kv_heads == heads else ("mqa" if kv_heads == 1 else "gqa")
    return {
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "kind": kind,
    }
