"""Unit tests for the C0 model builder and fine-tuning loop."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from darwin_ann.model import ModelConfig, TrainConfig, build_c0, finetune_c0
from tests.support import make_loaders


def test_build_c0_returns_two_label_classifier() -> None:
    model = build_c0(ModelConfig(use_mock=True, num_labels=2))

    assert isinstance(model, nn.Module)
    assert model.config.num_labels == 2
    assert model.classifier.out_features == 2

    input_ids = torch.randint(1, 5, (2, 128))
    attention_mask = torch.ones_like(input_ids)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)

    assert outputs.logits.shape == (2, 2)


def test_finetune_c0_one_epoch_saves_checkpoint(tmp_path: Path) -> None:
    loaders = make_loaders(tmp_path)
    model = build_c0(ModelConfig(use_mock=True, num_labels=2))
    cfg = TrainConfig(
        results_dir=tmp_path / "results",
        weights_dir=tmp_path / "models" / "c0",
        exp_id="run-1",
        epochs=1,
        patience=2,
        lr=1e-3,
        use_amp=False,
    )

    checkpoint = finetune_c0(
        model,
        loaders["train"],
        loaders["val"],
        cfg,
    )

    assert checkpoint == tmp_path / "models" / "c0" / "run-1"
    assert (checkpoint / "pytorch_model.bin").exists()
    assert (checkpoint / "config.json").exists()

    history = json.loads((checkpoint / "training_history.json").read_text(encoding="utf-8"))
    assert history["epochs_run"] == 1
    assert history["stopped_early"] is False
    assert isinstance(history["best_val_auc"], float)
    assert 0.0 <= history["best_val_auc"] <= 1.0
    assert history["history"][0]["val_auc"] == history["best_val_auc"]


def test_early_stopping_stops_when_val_auc_does_not_improve(
    tmp_path: Path,
) -> None:
    loaders = make_loaders(tmp_path)
    model = build_c0(ModelConfig(use_mock=True, num_labels=2))
    cfg = TrainConfig(
        results_dir=tmp_path / "results",
        weights_dir=tmp_path / "models" / "c0",
        exp_id="early-stop",
        epochs=10,
        patience=1,
        lr=0.0,
        use_amp=False,
    )

    checkpoint = finetune_c0(
        model,
        loaders["train"],
        loaders["val"],
        cfg,
    )

    history = json.loads((checkpoint / "training_history.json").read_text(encoding="utf-8"))
    assert history["epochs_run"] == 2
    assert history["stopped_early"] is True
