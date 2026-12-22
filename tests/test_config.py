"""Contract tests for configuration loading and resolution (ADR-0007)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from darwin_ann.config import (
    AppConfig,
    ModelConfig,
    load_config,
    model_config_from_payload,
    validate_exp_id,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "name",
    [
        "c0_synthetic.yaml",
        "c0_dnabert2.yaml",
        "c1_synthetic.yaml",
        "c1_pruning.yaml",
        "advtrain_synthetic.yaml",
        "freelb_synthetic.yaml",
        "adfar_synthetic.yaml",
        "sam_synthetic.yaml",
        "attacks/fgsm.yaml",
        "attacks/pgd.yaml",
    ],
)
def test_every_experiment_config_loads(name: str) -> None:
    app = load_config(CONFIGS / name)

    assert isinstance(app, AppConfig)
    assert app.seed == app.data.seed == app.training.seed
    assert app.exp_id == app.training.exp_id


def test_attack_configs_are_full_configs_with_their_own_exp_id() -> None:
    fgsm = load_config(CONFIGS / "attacks" / "fgsm.yaml")
    pgd = load_config(CONFIGS / "attacks" / "pgd.yaml")

    assert fgsm.attack is not None
    assert fgsm.attack.attack == "fgsm"
    assert fgsm.attack.iterations == (1,)
    assert fgsm.attack.source_exp_id == "EXP-SYNTHETIC-001"
    assert fgsm.data.splits_dir == Path("data/splits_synthetic")
    assert fgsm.exp_id == "EXP-SYNTHETIC-FGSM"
    assert fgsm.training.exp_id == fgsm.exp_id

    assert pgd.attack is not None
    assert pgd.attack.attack == "pgd"
    assert pgd.attack.iterations == (10, 20)
    assert pgd.exp_id == "EXP-SYNTHETIC-PGD"


def test_fgsm_rejects_iterations_other_than_one(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "c.yaml",
        "seed: 1\ndata: {}\nmodel: {}\ntraining: {}\n"
        "attack: {attack: fgsm, epsilon: [0.1], iterations: [2]}\n",
    )

    with pytest.raises(ValueError, match="iterations=1"):
        load_config(path)


def test_defaults_are_resolved_recursively() -> None:
    app = load_config(CONFIGS / "c1_pruning.yaml")

    # data comes from base.yaml
    assert app.data.max_length == 128
    assert app.data.split_tolerance == 0.03
    # model and training come from c0_dnabert2.yaml
    assert app.model.model_id == "zhihan1996/DNABERT-2-117M"
    assert app.training.lr == 3e-5
    # plasticity is declared in c1_pruning.yaml
    assert app.plasticity is not None
    assert app.plasticity.sparsity == 0.30


def test_synthetic_config_overrides_data_and_exp_id() -> None:
    app = load_config(CONFIGS / "c0_synthetic.yaml")

    assert app.model.model_id == "zhihan1996/DNABERT-2-117M"
    assert app.data.synthetic is True
    assert app.data.batch_size == 4
    assert app.data.max_length == 32
    assert app.data.raw_dir == Path("data/raw/circle_seq_synthetic")
    assert app.exp_id == "EXP-SYNTHETIC-001"


def test_c1_synthetic_config_targets_c0_and_writes_c1_weights() -> None:
    app = load_config(CONFIGS / "c1_synthetic.yaml")

    assert app.model.model_id == "zhihan1996/DNABERT-2-117M"
    assert app.data.raw_dir == Path("data/raw/circle_seq_synthetic")
    assert app.exp_id == "EXP-C1-SYNTHETIC"
    assert app.training.weights_dir == Path("models/c1")
    assert app.plasticity is not None
    assert app.plasticity.source_exp_id == "EXP-SYNTHETIC-001"
    assert app.plasticity.source_weights_dir == Path("models/c0")
    assert app.plasticity.recovery_epochs == 1


def test_c1_pruning_config_declares_its_c0_source() -> None:
    app = load_config(CONFIGS / "c1_pruning.yaml")

    assert app.plasticity is not None
    assert app.plasticity.source_exp_id == "EXP-C0-DNABERT2"
    assert app.plasticity.source_weights_dir == Path("models/c0")
    assert app.training.weights_dir == Path("models/c1")


def test_production_config_pins_revision_and_uses_data_batch_size() -> None:
    app = load_config(CONFIGS / "c0_dnabert2.yaml")

    assert app.model.revision == "7bce263b15377fc15361f52cfab88f8b586abda0"
    assert app.data.batch_size == 32
    assert app.training.exp_id == app.exp_id


def test_model_requires_a_pinned_revision() -> None:
    with pytest.raises(ValueError, match="revision"):
        ModelConfig(revision=None)
    with pytest.raises(ValueError, match="revision"):
        ModelConfig(revision="main")

    pinned = ModelConfig(revision="a" * 40)
    assert pinned.revision == "a" * 40


def test_to_dict_is_json_serializable_and_single_seed() -> None:
    app = load_config(CONFIGS / "c1_pruning.yaml")
    payload = app.to_dict()

    assert payload["seed"] == app.seed
    assert payload["data"]["seed"] == app.seed
    assert payload["training"]["seed"] == app.seed
    assert isinstance(payload["data"]["raw_dir"], str)
    json.dumps(payload)


def test_defaults_cycle_is_rejected(tmp_path: Path) -> None:
    _write(tmp_path / "a.yaml", "defaults: [b]\n")
    _write(tmp_path / "b.yaml", "defaults: [a]\n")

    with pytest.raises(ValueError, match="Ciclo"):
        load_config(tmp_path / "a.yaml")


def test_unknown_top_level_key_is_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "c.yaml",
        "seed: 1\ndata: {}\nmodel: {}\ntraining: {}\nextra: 1\n",
    )

    with pytest.raises(ValueError, match="Claves desconocidas"):
        load_config(path)


def test_unknown_section_key_is_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "c.yaml",
        "seed: 1\ndata: {nope: 1}\nmodel: {}\ntraining: {}\n",
    )

    with pytest.raises(ValueError, match="'data'"):
        load_config(path)


def test_section_level_seed_is_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "c.yaml",
        "seed: 1\ndata: {seed: 2}\nmodel: {}\ntraining: {}\n",
    )

    with pytest.raises(ValueError, match=r"data\.seed"):
        load_config(path)


def test_training_batch_size_is_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "c.yaml",
        "seed: 1\ndata: {}\nmodel: {}\ntraining: {batch_size: 4}\n",
    )

    with pytest.raises(ValueError, match=r"data\.batch_size"):
        load_config(path)


def test_invalid_source_exp_id_is_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "c.yaml",
        "seed: 1\ndata: {}\nmodel: {}\ntraining: {}\nplasticity: {source_exp_id: '../evil'}\n",
    )

    with pytest.raises(ValueError, match="exp_id"):
        load_config(path)


@pytest.mark.parametrize("exp_id", ["", ".", "..", "../evil", "a/b", "with space"])
def test_invalid_exp_id_is_rejected(exp_id: str) -> None:
    with pytest.raises(ValueError, match="exp_id"):
        validate_exp_id(exp_id)


def test_missing_default_is_reported(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", "defaults: [missing]\n")

    with pytest.raises(FileNotFoundError, match="missing"):
        load_config(path)


def test_missing_required_section_is_reported(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", "seed: 1\ndata: {}\nmodel: {}\n")

    with pytest.raises(ValueError, match="training"):
        load_config(path)


def test_model_config_from_payload_ignores_retired_mock_fields() -> None:
    payload = {
        "model_id": "zhihan1996/DNABERT-2-117M",
        "revision": "7bce263b15377fc15361f52cfab88f8b586abda0",
        "num_labels": 2,
        "dropout": 0.1,
        "freeze_embeddings": False,
        "use_mock": False,
        "mock_vocab_size": 32,
        "mock_hidden_size": 16,
    }

    cfg = model_config_from_payload(payload)

    assert cfg.revision == payload["revision"]
    assert cfg.num_labels == 2


def test_model_config_from_payload_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="desconocidos"):
        model_config_from_payload({"num_labels": 2, "misterio": 1})
