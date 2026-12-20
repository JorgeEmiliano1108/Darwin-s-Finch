"""Slow smoke test against the pinned real DNABERT-2 checkpoint.

Run explicitly with ``pytest -m slow``. The default suite excludes this marker
(ADR-0013).
"""

from __future__ import annotations

import json

import pytest
import torch

from darwin_ann.adversarial_eval import evaluate_on_c0_attacks
from darwin_ann.attack import (
    AttackContext,
    run_attack,
    write_attack_run_manifest,
)
from darwin_ann.c1 import build_c1_experiment, load_c1
from darwin_ann.config import ModelConfig, PlasticityConfig, TrainConfig
from darwin_ann.device import resolve_device
from darwin_ann.metrics import compute_attack_metrics
from darwin_ann.model import build_c0, extract_features, load_c0
from darwin_ann.plasticity import MaskedLinear
from darwin_ann.runs import sha256_path
from darwin_ann.tokenization import build_tokenizer, token_space_for
from darwin_ann.training import save_checkpoint

pytestmark = pytest.mark.slow

SEQUENCES = (
    "ACGTACGTACGTACGTACGTACGTACGTACGT",
    "ACGTACGTACGTACGTACGTACGTACGTACGA",
    "ACGTACGTACGTACGTACGTACGTACGTACCA",
    "ACGTACGTACGTACGTACGTACGTACGTAGGT",
)
LABELS = torch.tensor([0, 1, 0, 1], dtype=torch.long)


def _batch(tokenizer, *, max_length: int = 32) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        list(SEQUENCES),
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "labels": LABELS,
        "record_id": [f"SLOW-{index:02d}" for index in range(len(SEQUENCES))],
        "guide_seq": [sequence[:20] for sequence in SEQUENCES],
    }


def test_real_dnabert2_train_attack_c1_and_metrics(tmp_path) -> None:
    model_cfg = ModelConfig(use_mock=False, num_labels=2)
    tokenizer = build_tokenizer(model_cfg)
    model = build_c0(model_cfg)
    device = resolve_device("cpu")
    model.to(device)

    batch = _batch(tokenizer)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    model.train()
    outputs = model(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        labels=batch["labels"].to(device),
    )
    outputs.loss.backward()
    optimizer.step()
    model.zero_grad(set_to_none=True)

    weights_dir = tmp_path / "models" / "c0" / "EXP-SLOW-C0"
    train_cfg = TrainConfig(
        results_dir=tmp_path / "results" / "runs",
        weights_dir=tmp_path / "models" / "c0",
        exp_id="EXP-SLOW-C0",
        use_amp=False,
        device="cpu",
    )
    save_checkpoint(model, weights_dir, train_cfg)
    loaded = load_c0(model_cfg, weights_dir)

    features = extract_features(loaded, batch["input_ids"], batch["attention_mask"])
    assert features.shape[0] == len(SEQUENCES)
    assert features.shape[1] > 0
    assert torch.isfinite(features).all()

    token_space = token_space_for(
        tokenizer,
        model_id=model_cfg.model_id,
        revision=model_cfg.revision,
    )
    results_dir = tmp_path / "results" / "adversarial"
    context = AttackContext(
        model=loaded,
        token_space=token_space,
        model_hash=sha256_path(weights_dir),
        split_hash="slow-split",
        max_length=32,
        exp_id="EXP-SLOW-FGSM",
        source_exp_id="EXP-SLOW-C0",
        model_id=model_cfg.model_id,
        model_revision=model_cfg.revision,
        device="cpu",
        results_dir=results_dir,
    )
    attacks = [
        run_attack(
            [_batch(tokenizer)],
            context,
            attack="fgsm",
            epsilon=0.05,
            iterations=1,
            seed=42,
        ),
        run_attack(
            [_batch(tokenizer)],
            context,
            attack="pgd",
            epsilon=0.05,
            iterations=2,
            seed=42,
        ),
    ]
    manifest = write_attack_run_manifest(
        results_dir,
        exp_id="EXP-SLOW-FGSM",
        source_exp_id="EXP-SLOW-C0",
        model_hash=context.model_hash,
        split_hash=context.split_hash,
        runs=[attack.summary() for attack in attacks],
    )

    plasticity = PlasticityConfig(
        sparsity=0.30,
        noise_std=0.01,
        mask_ratio=0.1,
        recovery_epochs=0,
        source_exp_id="EXP-SLOW-C0",
    )
    c1_result = build_c1_experiment(
        loaded,
        [_batch(tokenizer)],
        [_batch(tokenizer)],
        [_batch(tokenizer)],
        TrainConfig(
            results_dir=tmp_path / "results" / "runs",
            weights_dir=tmp_path / "models" / "c1",
            exp_id="EXP-SLOW-C1",
            use_amp=False,
            device="cpu",
        ),
        plasticity,
        source_weights_sha256=context.model_hash,
    )
    assert any(isinstance(module, MaskedLinear) for module in c1_result.c1.model.modules())
    assert all(".encoder.layer.0." not in name for name in c1_result.c1.pruning_masks)

    reloaded = load_c1(model_cfg, c1_result.weights_directory)
    evaluations = evaluate_on_c0_attacks(reloaded, manifest, results_dir=results_dir, device="cpu")
    assert len(evaluations) == 2
    for evaluation in evaluations:
        metrics = compute_attack_metrics(
            evaluation.clean_logits,
            evaluation.adv_logits,
            evaluation.labels,
        )
        assert 0.0 <= metrics.asr <= 1.0
        assert -1.0 <= metrics.delta_auc <= 1.0

    plasticity_payload = json.loads(
        (c1_result.weights_directory / "plasticity.json").read_text(encoding="utf-8")
    )
    assert plasticity_payload["source_exp_id"] == "EXP-SLOW-C0"
