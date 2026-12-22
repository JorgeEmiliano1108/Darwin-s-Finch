"""Contract tests for the C0 model builder, evaluation and fine-tuning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from darwin_ann.config import ModelConfig, TrainConfig
from darwin_ann.model import (
    EvalResult,
    _prefer_portable_attention,
    evaluate,
    extract_features,
    finetune_c0,
    predict_logits,
)
from tests.support import encode, make_loaders


def _train_config(tmp_path: Path, exp_id: str = "run-1", **overrides: object) -> TrainConfig:
    values: dict[str, object] = {
        "results_dir": tmp_path / "results" / "runs",
        "weights_dir": tmp_path / "models" / "c0",
        "exp_id": exp_id,
        "epochs": 1,
        "patience": 2,
        "lr": 5e-5,
        "use_amp": False,
    }
    values.update(overrides)
    return TrainConfig(**values)  # type: ignore[arg-type]


def _constant_loader(tokenizer: object, label: int, n: int = 4) -> DataLoader:
    batch = {
        **encode(tokenizer, ["ACGTACGTACGTACGTACGT"] * n),
        "labels": torch.full((n,), label, dtype=torch.long),
    }
    return DataLoader([batch], batch_size=1, collate_fn=lambda items: items[0])


def test_build_c0_returns_two_label_classifier(
    real_model: nn.Module, real_tokenizer: object
) -> None:
    model = real_model

    assert isinstance(model, nn.Module)
    assert model.config.num_labels == 2
    assert model.classifier.out_features == 2

    encoded = encode(real_tokenizer, ["ACGTACGTACGTACGTACGT", "TGCATGCATGCATGCATGCA"])
    outputs = model(**encoded)

    assert outputs.logits.shape == (2, 2)


class _AttentionBlock(nn.Module):
    """Minimal stand-in for DNABERT-2's attention flags."""

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.p_dropout = dropout
        self.dropout = nn.Dropout(dropout)


def test_portable_attention_is_always_forced() -> None:
    model = nn.Sequential(_AttentionBlock(), _AttentionBlock())

    _prefer_portable_attention(model, dropout=0.0)

    for block in model:
        assert block.p_dropout > 0
        assert block.dropout.p == 0.0

    _prefer_portable_attention(model, dropout=0.1)

    for block in model:
        assert block.p_dropout == 0.1
        assert block.dropout.p == 0.1


def test_predict_logits_returns_cpu_logits_without_changing_mode(
    real_model: nn.Module, real_tokenizer: object
) -> None:
    model = real_model
    model.train()
    encoded = encode(real_tokenizer, ["ACGTACGTACGTACGTACGT"] * 3)

    logits = predict_logits(model, encoded["input_ids"], encoded["attention_mask"])

    assert logits.shape == (3, 2)
    assert logits.device.type == "cpu"
    assert model.training is True


def test_extract_features_returns_pooled_cpu_features_without_changing_mode(
    real_model: nn.Module, real_tokenizer: object
) -> None:
    model = real_model
    model.train()
    encoded = encode(real_tokenizer, ["ACGTACGTACGTACGTACGT"] * 3)

    features = extract_features(model, encoded["input_ids"], encoded["attention_mask"])
    again = extract_features(model, encoded["input_ids"], encoded["attention_mask"])

    assert features.shape == (3, model.config.hidden_size)
    assert features.device.type == "cpu"
    assert torch.equal(features, again)
    assert model.training is True
    with pytest.raises(ValueError, match="forma"):
        extract_features(
            model,
            torch.zeros(3, dtype=torch.long),
            encoded["attention_mask"],
        )


def test_extract_features_supports_tuple_base_outputs() -> None:
    class _FakeBase(nn.Module):
        def forward(self, input_ids, attention_mask=None):
            hidden = torch.arange(2 * 5 * 4, dtype=torch.float32).reshape(2, 5, 4)
            pooled = torch.full((2, 4), 7.0)
            return (hidden, pooled)

    class _FakeClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bert = _FakeBase()

        def forward(self, input_ids, attention_mask=None, labels=None):
            raise AssertionError("extract_features must use the base model seam")

    model = _FakeClassifier()
    features = extract_features(model, torch.zeros(2, 5, dtype=torch.long), torch.ones(2, 5))

    assert features.shape == (2, 4)
    assert torch.equal(features, torch.full((2, 4), 7.0))


def test_evaluate_returns_metrics(
    tmp_path: Path, real_model: nn.Module, real_tokenizer: object
) -> None:
    loaders = make_loaders(tmp_path, n_guides=20, tokenizer=real_tokenizer)
    model = real_model

    result = evaluate(model, loaders["val"])

    assert isinstance(result, EvalResult)
    assert result.n_examples > 0
    assert 0.0 <= result.auc <= 1.0
    assert 0.0 <= result.accuracy <= 1.0
    assert 0.0 <= result.positive_rate <= 1.0
    assert set(result.to_dict()) == {
        "loss",
        "auc",
        "accuracy",
        "n_examples",
        "positive_rate",
    }


def test_evaluate_rejects_single_class_split(real_model: nn.Module, real_tokenizer: object) -> None:
    model = real_model

    with pytest.raises(ValueError, match="una sola clase"):
        evaluate(model, _constant_loader(real_tokenizer, label=0))


def test_finetune_c0_one_epoch_saves_checkpoint_and_run_artifacts(
    tmp_path: Path, real_model: nn.Module, real_tokenizer: object, model_config: ModelConfig
) -> None:
    loaders = make_loaders(tmp_path, n_guides=20, records_per_guide=2, tokenizer=real_tokenizer)
    model = real_model
    cfg = _train_config(tmp_path)

    run_directory = finetune_c0(
        model,
        loaders["train"],
        loaders["val"],
        cfg,
        test_loader=loaders["test"],
        data_info={"splits_manifest": "sha256:abc"},
    )

    checkpoint_dir = tmp_path / "models" / "c0" / "run-1"
    assert run_directory == tmp_path / "results" / "runs" / "run-1"
    assert (checkpoint_dir / "pytorch_model.bin").exists()
    assert (checkpoint_dir / "config.json").exists()

    # Weights never live in the run directory and vice versa.
    assert not (run_directory / "pytorch_model.bin").exists()
    assert not (checkpoint_dir / "run_manifest.json").exists()

    history = json.loads((run_directory / "training_history.json").read_text(encoding="utf-8"))
    assert history["epochs_run"] == 1
    assert history["stopped_early"] is False
    assert isinstance(history["best_val_auc"], float)
    assert 0.0 <= history["best_val_auc"] <= 1.0
    assert history["history"][0]["val_auc"] == history["best_val_auc"]

    metrics = json.loads((run_directory / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["split"] == "test"
    assert 0.0 <= metrics["auc"] <= 1.0
    assert metrics["n_examples"] > 0

    manifest = json.loads((run_directory / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["exp_id"] == "run-1"
    assert manifest["status"] == "success"
    assert manifest["schema_version"] == 1
    assert manifest["seed"] == cfg.seed
    assert manifest["data"] == {"splits_manifest": "sha256:abc"}
    assert manifest["model_id"] == model_config.model_id
    assert manifest["weights"]["path"] == str(checkpoint_dir)
    assert len(manifest["weights"]["sha256"]) == 64
    assert manifest["environment"]["git_sha"]
    assert manifest["training"]["epochs_run"] == 1

    assert (run_directory / "resolved_config.yaml").exists()


def test_finetune_c0_is_write_once_and_honours_overwrite(
    tmp_path: Path, real_model: nn.Module, real_tokenizer: object
) -> None:
    loaders = make_loaders(tmp_path, n_guides=20, records_per_guide=2, tokenizer=real_tokenizer)
    model = real_model
    cfg = _train_config(tmp_path)

    finetune_c0(model, loaders["train"], loaders["val"], cfg)

    with pytest.raises(FileExistsError, match="ya existe"):
        finetune_c0(model, loaders["train"], loaders["val"], cfg)

    finetune_c0(
        model,
        loaders["train"],
        loaders["val"],
        _train_config(tmp_path, overwrite=True),
    )

    assert (tmp_path / "results" / "runs" / "run-1" / "run_manifest.json").exists()


def test_early_stopping_stops_when_val_auc_does_not_improve(
    tmp_path: Path, real_model: nn.Module, real_tokenizer: object
) -> None:
    loaders = make_loaders(tmp_path, n_guides=20, records_per_guide=2, tokenizer=real_tokenizer)
    model = real_model
    cfg = _train_config(tmp_path, exp_id="early-stop", epochs=10, patience=1, lr=0.0)

    run_directory = finetune_c0(model, loaders["train"], loaders["val"], cfg)

    history = json.loads((run_directory / "training_history.json").read_text(encoding="utf-8"))
    assert history["epochs_run"] == 2
    assert history["stopped_early"] is True


def test_finetune_c0_adversarial_training_uses_the_token_space(
    tmp_path: Path,
    real_model: nn.Module,
    real_tokenizer: object,
    real_token_space,
) -> None:
    loaders = make_loaders(tmp_path, n_guides=20, records_per_guide=2, tokenizer=real_tokenizer)
    model = real_model
    cfg = _train_config(tmp_path, exp_id="adv-1", adversarial=True, adv_epsilon=0.01)

    run_directory = finetune_c0(
        model,
        loaders["train"],
        loaders["val"],
        cfg,
        test_loader=loaders["test"],
        token_space=real_token_space,
    )

    manifest = json.loads((run_directory / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["training"]["adversarial"] is True
    assert manifest["training"]["adv_attack"] == "fgsm"
    assert manifest["training"]["adv_epsilon"] == pytest.approx(0.01)
    assert manifest["training"]["adv_iterations"] == 1


def test_finetune_c0_requires_a_token_space_for_adversarial(
    tmp_path: Path, real_model: nn.Module, real_tokenizer: object
) -> None:
    loaders = make_loaders(tmp_path, n_guides=20, records_per_guide=2, tokenizer=real_tokenizer)
    model = real_model
    cfg = _train_config(tmp_path, exp_id="adv-2", adversarial=True)

    with pytest.raises(ValueError, match="token_space"):
        finetune_c0(model, loaders["train"], loaders["val"], cfg, test_loader=loaders["test"])


def test_finetune_c0_freelb_training_averages_its_trajectory(
    tmp_path: Path,
    real_model: nn.Module,
    real_tokenizer: object,
    real_token_space,
) -> None:
    loaders = make_loaders(tmp_path, n_guides=20, records_per_guide=2, tokenizer=real_tokenizer)
    model = real_model
    cfg = _train_config(
        tmp_path,
        exp_id="freelb-1",
        adversarial=True,
        adv_attack="freelb",
        adv_steps=3,
    )

    run_directory = finetune_c0(
        model,
        loaders["train"],
        loaders["val"],
        cfg,
        test_loader=loaders["test"],
        token_space=real_token_space,
    )

    manifest = json.loads((run_directory / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["training"]["adversarial"] is True
    assert manifest["training"]["adv_attack"] == "freelb"
    assert manifest["training"]["adv_steps"] == 3
    assert manifest["training"]["adv_iterations"] == 1


def test_finetune_c0_adfar_records_the_scatter_weight(
    tmp_path: Path,
    real_model: nn.Module,
    real_tokenizer: object,
    real_token_space,
) -> None:
    loaders = make_loaders(tmp_path, n_guides=20, records_per_guide=2, tokenizer=real_tokenizer)
    model = real_model
    cfg = _train_config(
        tmp_path,
        exp_id="adfar-1",
        adversarial=True,
        adv_attack="adfar",
        adv_iterations=2,
        adv_beta=0.5,
    )

    run_directory = finetune_c0(
        model,
        loaders["train"],
        loaders["val"],
        cfg,
        test_loader=loaders["test"],
        token_space=real_token_space,
    )

    manifest = json.loads((run_directory / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["training"]["adv_attack"] == "adfar"
    assert manifest["training"]["adv_beta"] == pytest.approx(0.5)
    assert manifest["training"]["adv_iterations"] == 2


def test_finetune_c0_robust_sam_trains_and_records(
    tmp_path: Path,
    real_model: nn.Module,
    real_tokenizer: object,
    real_token_space,
) -> None:
    loaders = make_loaders(tmp_path, n_guides=20, records_per_guide=2, tokenizer=real_tokenizer)
    model = real_model
    cfg = _train_config(
        tmp_path,
        exp_id="sam-1",
        adversarial=True,
        sam=True,
        sam_rho=0.05,
    )

    run_directory = finetune_c0(
        model,
        loaders["train"],
        loaders["val"],
        cfg,
        test_loader=loaders["test"],
        token_space=real_token_space,
    )

    manifest = json.loads((run_directory / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["training"]["sam"] is True
    assert manifest["training"]["sam_rho"] == pytest.approx(0.05)
    assert (tmp_path / "models" / "c0" / "sam-1" / "pytorch_model.bin").exists()


def test_train_config_rejects_invalid_defense_settings() -> None:
    with pytest.raises(ValueError, match="sam_rho"):
        TrainConfig(exp_id="bad-sam", sam_rho=0.0)
    with pytest.raises(ValueError, match="adv_beta"):
        TrainConfig(exp_id="bad-adfar", adv_beta=-1.0)
