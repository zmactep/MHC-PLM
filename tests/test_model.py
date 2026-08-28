from __future__ import annotations

import dataclasses

import torch

from mhc2_plm.config import ModelConfig, OptimizationConfig
from mhc2_plm.data import Example
from mhc2_plm.dataset import ProteinBatchCollator, SmallProteinTokenizer
from mhc2_plm.engine import compute_loss
from mhc2_plm.model import CoreInteractionModel, masked_logmeanexp
from mhc2_plm.runtime import checkpoint_model_state


def make_examples(task: str) -> list[Example]:
    return [
        Example(
            task=task,
            peptide="ACDEFGHIKLMNPQ",
            target=0.8 if task == "ba" else 1.0,
            context="NNNNNNCCCCCC",
            allele_names=("A", "B"),
            mhc_sequences=("ACDEFGHIKLMNPQRSTVWY", "YWVTSRQPNMLKIHGFEDCA"),
        ),
        Example(
            task=task,
            peptide="RSTVWYACDEFGH",
            target=0.2 if task == "ba" else 0.0,
            context="AAAAAAGGGGGG",
            allele_names=("A",),
            mhc_sequences=("ACDEFGHIKLMNPQRSTVWY",),
        ),
    ]


def make_model_and_batch(task: str):
    tokenizer = SmallProteinTokenizer()
    collator = ProteinBatchCollator(
        tokenizer,
        max_peptide_length=32,
        max_context_length=16,
        max_mhc_length=64,
        max_alleles=8,
    )
    config = ModelConfig(
        d_model=32,
        encoder_layers=1,
        encoder_heads=4,
        interaction_dim=32,
        interaction_heads=4,
        interaction_layers=1,
        dropout=0.0,
        backbone_chunk_size=1,
    )
    model = CoreInteractionModel(config, vocab_size=tokenizer.vocab_size)
    return model, collator(make_examples(task))


def test_forward_backward_for_ba_and_el() -> None:
    for task in ("ba", "el"):
        model, batch = make_model_and_batch(task)
        output = model(batch)
        loss, components = compute_loss(
            output,
            batch,
            task=task,
            config=OptimizationConfig(core_entropy_weight=1e-4),
        )
        loss.backward()

        assert output.ba_logits.shape == (2,)
        assert output.el_logits.shape == (2,)
        assert output.register_mask.shape[:2] == (2, 2)
        assert torch.isfinite(loss)
        assert components["primary"] >= 0.0
        assert any(parameter.grad is not None for parameter in model.parameters())
        assert all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )


def test_context_affects_el_but_not_ba_logits() -> None:
    model, batch = make_model_and_batch("el")
    model.eval()
    with torch.inference_mode():
        baseline = model(batch)
        changed = dataclasses.replace(
            batch,
            context_input_ids=batch.context_input_ids.flip(dims=(1,)),
        )
        modified = model(changed)

    assert torch.allclose(baseline.ba_logits, modified.ba_logits)
    assert not torch.allclose(baseline.el_logits, modified.el_logits)


def test_logmeanexp_pooling_respects_mask_and_temperature() -> None:
    values = torch.tensor([[0.0, 1.0, 100.0]])
    mask = torch.tensor([[True, True, False]])
    pooled = masked_logmeanexp(values, mask, dim=(1,), temperature=0.2)

    assert 0.0 < pooled.item() < 1.0


def test_optimizer_groups_are_unique_and_exclude_vector_decay() -> None:
    model, _ = make_model_and_batch("ba")
    groups = model.trainable_parameter_groups(
        backbone_lr=1e-4,
        head_lr=1e-3,
        weight_decay=0.01,
    )
    identifiers = [id(parameter) for group in groups for parameter in group["params"]]

    assert len(identifiers) == len(set(identifiers))
    assert set(identifiers) == {
        id(parameter) for parameter in model.parameters() if parameter.requires_grad
    }
    assert {float(group["weight_decay"]) for group in groups} == {0.0, 0.01}


def test_checkpoint_omits_frozen_backbone_tensors() -> None:
    model, _ = make_model_and_batch("ba")
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False

    state, partial = checkpoint_model_state(model)
    trainable_names = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }

    assert partial
    assert set(state) == trainable_names
    assert not any(name.startswith("backbone.") for name in state)
