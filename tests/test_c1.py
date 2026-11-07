"""Contract tests for C1 assembly, persistence and reload (ADR-0001/0004)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from darwin_ann.c1 import build_c1_experiment, load_c1
from darwin_ann.config import ModelConfig, PlasticityConfig, TrainConfig
from darwin_ann.model import build_c0, predict_logits
from darwin_ann.plasticity import MaskedLinear, load_masks
from darwin_ann.runs import sha256_path
from tests.support import make_loaders


def _train_config(tmp_path: Path, exp_id: str = "c1-run", **overrides: object) -> TrainConfig:
    values: dict[str, object] = {
        "results_dir": tmp_path / "results" / "runs",
        "weights_dir": tmp_path / "models" / "c1",
        "exp_id": exp_id,
        "epochs": 1,
        "patience": 2,
        "lr": 1e-3,
        "use_amp": False,
    }
    values.update(overrides)
    return TrainConfig(**values)  # type: ignore[arg-type]


def _plasticity(**overrides: object) -> PlasticityConfig:
    values: dict[str, object] = {
        "sparsity": 0.25,
        "noise_std": 0.02,
        "mask_ratio": 0.2,
        "recovery_epochs": 0,
        "source_exp_id": "EXP-C0-SOURCE",
    }
    values.update(overrides)
    return PlasticityConfig(**values)  # type: ignore[arg-type]


def _mock_model() -> torch.nn.Module:
    torch.manual_seed(7)
    return build_c0(ModelConfig(use_mock=True, num_labels=2))


def _build(
    tmp_path: Path,
    model: torch.nn.Module,
    config: TrainConfig,
    plasticity: PlasticityConfig,
):
    loaders = make_loaders(tmp_path)
    return build_c1_experiment(
        model,
        loaders["train"],
        loaders["val"],
        loaders["test"],
        config,
        plasticity,
        data_info={"splits_manifest": "sha256:abc"},
        source_weights_sha256="a" * 64,
    )


def test_c1_without_recovery_writes_masks_and_manifest(tmp_path: Path) -> None:
    model = _mock_model()
    before = {name: value.clone() for name, value in model.state_dict().items()}

    result = _build(tmp_path, model, _train_config(tmp_path), _plasticity())

    run_directory = tmp_path / "results" / "runs" / "c1-run"
    weights_directory = tmp_path / "models" / "c1" / "c1-run"
    assert result.run_directory == run_directory
    assert result.weights_directory == weights_directory

    for name in ("run_manifest.json", "metrics.json", "resolved_config.yaml"):
        assert (run_directory / name).exists()
    for name in ("pytorch_model.bin", "config.json", "pruning_masks.pt", "diversity_masks.pt"):
        assert (weights_directory / name).exists()

    plasticity = json.loads((weights_directory / "plasticity.json").read_text(encoding="utf-8"))
    assert plasticity["source_exp_id"] == "EXP-C0-SOURCE"
    assert plasticity["source_weights_sha256"] == "a" * 64
    assert plasticity["n_pruned"] == 64
    assert plasticity["n_eligible"] == 256
    assert plasticity["pruning_masks_sha256"] == sha256_path(weights_directory / "pruning_masks.pt")
    assert plasticity["diversity_masks_sha256"] == sha256_path(
        weights_directory / "diversity_masks.pt"
    )

    manifest = json.loads((run_directory / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["exp_id"] == "c1-run"
    assert manifest["seed"] == 42
    assert manifest["training"]["recovery_epochs"] == 0
    assert manifest["training"]["source_exp_id"] == "EXP-C0-SOURCE"
    assert manifest["weights"]["sha256"] == sha256_path(weights_directory)
    assert manifest["metrics"] == result.metrics
    assert not (weights_directory / "run_manifest.json").exists()

    assert isinstance(result.c1.model.encoder, MaskedLinear)
    for name, value in before.items():
        assert torch.equal(model.state_dict()[name], value)


def test_load_c1_roundtrip_reproduces_logits(tmp_path: Path) -> None:
    result = _build(tmp_path, _mock_model(), _train_config(tmp_path), _plasticity())
    weights_directory = result.weights_directory

    loaded = load_c1(ModelConfig(use_mock=True, num_labels=2), weights_directory)

    assert isinstance(loaded.encoder, MaskedLinear)
    effective = load_masks(weights_directory / "diversity_masks.pt")["encoder"]
    assert torch.equal(loaded.encoder.mask, effective)

    input_ids = torch.randint(1, 5, (6, 16))
    attention_mask = torch.ones_like(input_ids)
    expected = predict_logits(result.c1.model, input_ids, attention_mask)
    actual = predict_logits(loaded, input_ids, attention_mask)
    assert torch.allclose(expected, actual, atol=1e-6)


def test_c1_recovery_writes_history_and_keeps_masks(tmp_path: Path) -> None:
    result = _build(
        tmp_path,
        _mock_model(),
        _train_config(tmp_path),
        _plasticity(recovery_epochs=1),
    )

    history = json.loads(
        (result.run_directory / "training_history.json").read_text(encoding="utf-8")
    )
    assert history["epochs_run"] == 1

    manifest = json.loads((result.run_directory / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["training"]["epochs_run"] == 1
    assert manifest["training"]["recovery_epochs"] == 1

    saved = torch.load(
        result.weights_directory / "pytorch_model.bin",
        map_location="cpu",
        weights_only=True,
    )
    diversity = load_masks(result.weights_directory / "diversity_masks.pt")["encoder"]
    assert torch.equal(saved["encoder.mask"], diversity)

    loaded = load_c1(ModelConfig(use_mock=True, num_labels=2), result.weights_directory)
    input_ids = torch.randint(1, 5, (4, 16))
    attention_mask = torch.ones_like(input_ids)
    assert torch.allclose(
        predict_logits(result.c1.model, input_ids, attention_mask),
        predict_logits(loaded, input_ids, attention_mask),
        atol=1e-6,
    )


def test_c1_requires_a_source_experiment(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="source_exp_id"):
        _build(
            tmp_path,
            _mock_model(),
            _train_config(tmp_path),
            _plasticity(source_exp_id=None),
        )


def test_c1_is_write_once_and_honours_overwrite(tmp_path: Path) -> None:
    config = _train_config(tmp_path)

    _build(tmp_path, _mock_model(), config, _plasticity())

    with pytest.raises(FileExistsError, match="ya existe"):
        _build(tmp_path, _mock_model(), config, _plasticity())

    _build(
        tmp_path,
        _mock_model(),
        _train_config(tmp_path, overwrite=True),
        _plasticity(),
    )

    assert (tmp_path / "models" / "c1" / "c1-run" / "plasticity.json").exists()
