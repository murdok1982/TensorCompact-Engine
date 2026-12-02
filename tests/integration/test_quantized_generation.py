"""AC-136: a quantized compressed artifact generates and reports its accuracy delta.

The quantizer is a reference path (dequantize-then-matmul), so this test proves
correct execution and quantifies the drift; it does not claim a speedup.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch

from tensorcompact.cli import app
from tensorcompact.core.config import GenerationConfig
from tensorcompact.runtime.execution_engine import build_runtime_model
from tensorcompact.runtime.generation_engine import generate
from tensorcompact.serialization.loader import load_compressed_model


@pytest.mark.integration
def test_quantized_generation_completes_and_reports_delta(  # type: ignore[no-untyped-def]
    tmp_path: Path,
    compressed_artifact,
    tiny_model,
) -> None:
    from typer.testing import CliRunner

    artifact, _result = compressed_artifact
    quantized = tmp_path / "quantized"
    invocation = CliRunner().invoke(
        app,
        [
            "quantize",
            "--model",
            str(artifact),
            "--out",
            str(quantized),
            "--precision",
            "int8",
        ],
    )
    assert invocation.exit_code == 0, invocation.output

    fp_runtime = build_runtime_model(load_compressed_model(artifact), copy.deepcopy(tiny_model))
    q_runtime = build_runtime_model(load_compressed_model(quantized), copy.deepcopy(tiny_model))
    assert q_runtime.stats()["quantized_layers"] >= 1

    config = GenerationConfig(max_new_tokens=4, greedy=True)
    fp_tokens = generate(fp_runtime.model, [[1, 2, 3]], config, seed=0)
    q_tokens = generate(q_runtime.model, [[1, 2, 3]], config, seed=0)
    assert len(fp_tokens.sequences[0]) == 3 + 4
    assert len(q_tokens.sequences[0]) == 3 + 4

    torch.manual_seed(0)
    input_ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        fp_logits = fp_runtime.model(input_ids=input_ids).logits.float()
        q_logits = q_runtime.model(input_ids=input_ids).logits.float()
    fp_log_probs = torch.log_softmax(fp_logits, dim=-1)
    q_log_probs = torch.log_softmax(q_logits, dim=-1)
    kl = float((fp_log_probs.exp() * (fp_log_probs - q_log_probs)).sum(dim=-1).mean())
    agreement = float((fp_logits.argmax(-1) == q_logits.argmax(-1)).float().mean())

    report = {
        "acceptance_criterion": "AC-136",
        "artifact": str(artifact.name),
        "quantized_artifact": str(quantized.name),
        "quantized_layers": q_runtime.stats()["quantized_layers"],
        "generated_tokens": len(q_tokens.sequences[0]) - 3,
        "accuracy_delta": {
            "mean_kl_fp_to_quantized": kl,
            "top1_agreement": agreement,
            "reference_path": True,
        },
    }
    (tmp_path / "quantized_generation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )

    assert math.isfinite(kl) and kl >= 0.0
    assert 0.0 <= agreement <= 1.0
    assert kl < 10.0, "int8 reference quantization should not destroy the distribution"
    # Top-1 agreement is *reported*, not thresholded: the fixture is a randomly
    # initialised 2-layer model whose logits are nearly uniform, so tiny weight
    # perturbations legitimately flip the argmax. A real quality threshold needs
    # a pretrained checkpoint and a task corpus (Tier 2 evaluation).
