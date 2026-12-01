"""Greedy / sampled generation, independent of the compression pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from tensorcompact.core.config import GenerationConfig


@dataclass
class GenerationOutput:
    sequences: list[list[int]]
    tokens_generated: int
    stopped_on: list[int | None]

    def to_json(self) -> dict[str, Any]:
        return {
            "sequences": self.sequences,
            "tokens_generated": self.tokens_generated,
            "stopped_on": self.stopped_on,
        }


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    prompts: Sequence[Sequence[int]],
    config: GenerationConfig | None = None,
    *,
    seed: int = 0,
) -> GenerationOutput:
    """Autoregressive generation with explicit stop handling."""
    config = config or GenerationConfig()
    if not prompts:
        return GenerationOutput(sequences=[], tokens_generated=0, stopped_on=[])

    lengths = {len(p) for p in prompts}
    if len(lengths) != 1:
        raise ValueError("all prompts in a batch must share the same length")
    device = next(model.parameters()).device
    input_ids = torch.tensor(list(prompts), dtype=torch.long, device=device)
    sequences = [list(p) for p in prompts]
    stopped: list[int | None] = [None] * len(prompts)

    generator = torch.Generator(device="cpu").manual_seed(seed)

    for _step in range(config.max_new_tokens):
        out = model(input_ids=input_ids)
        logits = out.logits[:, -1, :].float()
        if config.greedy or config.temperature == 0.0:
            next_tokens = logits.argmax(dim=-1)
        else:
            scaled = logits / config.temperature
            probs = torch.softmax(scaled, dim=-1)
            next_tokens = (
                torch.multinomial(probs.cpu(), 1, generator=generator).squeeze(-1).to(device)
            )
        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=1)
        for i, token in enumerate(next_tokens.tolist()):
            if stopped[i] is None:
                sequences[i].append(int(token))
                if int(token) in set(config.stop_tokens):
                    stopped[i] = int(token)

    return GenerationOutput(
        sequences=sequences,
        tokens_generated=config.max_new_tokens,
        stopped_on=stopped,
    )


def decode_via_tokenizer(tokenizer: Any, token_ids: list[int]) -> str:
    try:
        return str(tokenizer.decode(token_ids, skip_special_tokens=True))
    except Exception:  # pragma: no cover - tokenizer variance
        return " ".join(str(t) for t in token_ids)
