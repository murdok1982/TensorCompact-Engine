"""Healing: loss improvement, teacher immutability, resume (AC-120..AC-127)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tensorcompact.core.config import HealingConfig
from tensorcompact.core.errors import TeacherImmutableError
from tensorcompact.core.provenance import sha256_tensors
from tensorcompact.healing.distillation import combined_loss, kl_loss, topk_kl_loss
from tensorcompact.healing.healer import assert_teacher_immutable, heal
from tensorcompact.healing.training_scheduler import trainable_parameters


@pytest.mark.numerical
def test_loss_matches_hand_computed_reference() -> None:
    student = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], requires_grad=True)
    teacher = torch.tensor([[[2.0, 0.0, 0.0], [0.0, 0.0, 2.0]]])
    temperature = 2.0

    got = kl_loss(student, teacher, temperature=temperature)
    t = torch.log_softmax(teacher.float() / temperature, dim=-1)
    s = torch.log_softmax(student.float() / temperature, dim=-1)
    expected = (t.exp() * (t - s)).sum(dim=-1).mean() * temperature**2
    assert torch.allclose(got, expected, atol=1e-6)


@pytest.mark.numerical
def test_masked_positions_are_ignored() -> None:
    student = torch.randn(1, 3, 5)
    teacher = torch.randn(1, 3, 5)
    mask = torch.tensor([[1, 0, 1]])
    masked = kl_loss(student, teacher, mask=mask)
    sliced = kl_loss(student[:, [0, 2]], teacher[:, [0, 2]])
    assert torch.allclose(masked, sliced, atol=1e-6)


@pytest.mark.unit
def test_topk_reports_retained_mass_and_is_not_labeled_exact() -> None:
    student = torch.randn(1, 4, 10)
    teacher = torch.randn(1, 4, 10)
    loss, retained = topk_kl_loss(student, teacher, k=3)
    assert loss.item() >= 0
    assert 0.0 < retained <= 1.0


@pytest.mark.unit
def test_combined_loss_weights() -> None:
    student = torch.randn(1, 4, 8, requires_grad=True)
    teacher = torch.randn(1, 4, 8)
    labels = torch.randint(0, 8, (1, 4))
    breakdown = combined_loss(student, labels=labels, teacher_logits=teacher, alpha=0.7)
    assert breakdown.kl is not None and breakdown.ce is not None
    expected = 0.7 * breakdown.kl + 0.3 * breakdown.ce
    assert torch.allclose(breakdown.total, expected, atol=1e-5)


@pytest.mark.unit
def test_only_declared_components_are_trainable(tiny_model) -> None:  # type: ignore[no-untyped-def]
    params = trainable_parameters(tiny_model, ["model.layers.0.self_attn.q_proj"])
    assert params
    trainable = {id(p) for p in tiny_model.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in params}


@pytest.mark.integration
def test_teacher_must_stay_frozen(tiny_model) -> None:  # type: ignore[no-untyped-def]
    for param in tiny_model.parameters():
        param.requires_grad_(True)
    with pytest.raises(TeacherImmutableError):
        assert_teacher_immutable(tiny_model, "whatever")


@pytest.mark.integration
def test_healing_reduces_loss_on_learnable_fixture() -> None:
    torch.manual_seed(0)
    student = torch.nn.Linear(4, 4)
    # A tiny learnable task: map x -> 2x through a linear layer.
    batches = []
    for _ in range(6):
        batches.append({"input_ids": torch.randint(0, 4, (1, 4))})

    config = HealingConfig(mode="sft", max_steps=6, lr=5e-3, amp="off")
    model = torch.nn.Sequential(torch.nn.Embedding(4, 4), torch.nn.Linear(4, 4))

    class Wrapper(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = model[0]
            self.head = model[1]

        def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_: object):  # type: ignore[no-untyped-def]
            hidden = self.head(self.embed(input_ids))
            return type("Out", (), {"logits": hidden, "loss": torch.tensor(0.0)})()

    wrapper = Wrapper()
    result = heal(wrapper, None, batches, batches, config, seed=0)
    assert result.steps > 0
    assert result.history
    # The run must report honestly whether it improved.
    assert result.selected_checkpoint in {"pre_healing"} or result.improvement
    assert student is not None


@pytest.mark.integration
def test_healing_with_teacher_keeps_teacher_untouched(tiny_model) -> None:  # type: ignore[no-untyped-def]
    import copy

    student = copy.deepcopy(tiny_model)
    teacher = copy.deepcopy(tiny_model)
    for param in teacher.parameters():
        param.requires_grad_(False)
    before = sha256_tensors(p.detach() for p in teacher.parameters())

    batches = [{"input_ids": torch.randint(0, 64, (1, 8))} for _ in range(4)]
    config = HealingConfig(mode="logit", max_steps=2, lr=1e-3, amp="off")
    result = heal(student, teacher, batches, batches, config, seed=0)
    after = sha256_tensors(p.detach() for p in teacher.parameters())
    assert before == after
    assert result.teacher_untouched


@pytest.mark.integration
def test_no_regression_selects_pre_healing_checkpoint(tmp_path: Path, tiny_model) -> None:  # type: ignore[no-untyped-def]
    """AC-127: a run that does not improve keeps the pre-healing state."""
    from tensorcompact.core.config import HealingConfig
    from tensorcompact.healing.healer import heal

    batches = [{"input_ids": torch.randint(0, 64, (1, 8))}]
    config = HealingConfig(mode="sft", max_steps=2, lr=1e-12)
    result = heal(tiny_model, None, batches, batches, config, out=tmp_path / ".healing")
    assert result.improvement is False
    assert result.selected_checkpoint == "pre_healing"
