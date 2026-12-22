"""Contract tests for metrics reporting and tracking (ADR-0012)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch

from darwin_ann.artifacts import write_once_json
from darwin_ann.attack import AttackContext, run_attack, write_attack_run_manifest
from darwin_ann.config import ModelConfig, PlasticityConfig, TrainConfig
from darwin_ann.metrics_report import (
    build_adapted_metrics_records,
    build_ensemble_metrics_records,
    build_metrics_records,
    metric_id,
    write_metrics_records,
)
from darwin_ann.plasticity import build_c1, save_masks
from darwin_ann.runs import build_run_manifest, sha256_path, write_run_manifest
from darwin_ann.tokenization import TokenSpace
from darwin_ann.training import save_checkpoint
from tests.support import encode

SEQUENCES = (
    "ACGTACGTACGTACGTACGTACGT",
    "ACGT-ACGTACGTACGTACGTACGA",
)


def _loader(tokenizer: Any, *, max_length: int = 30) -> list[dict[str, torch.Tensor]]:
    encodings = encode(tokenizer, list(SEQUENCES), max_length=max_length)
    return [
        {
            "input_ids": encodings["input_ids"],
            "attention_mask": encodings["attention_mask"],
            "labels": torch.tensor([0, 1], dtype=torch.long),
            "record_id": ["R0", "R1"],
            "guide_seq": ["ACGTACGTACGTACGTACGT", "TTTTACGTACGTACGTACGT"],
        }
    ]


def _train_config(tmp_path: Path, weights_dir: Path, exp_id: str) -> TrainConfig:
    return TrainConfig(
        results_dir=tmp_path / "results" / "runs",
        weights_dir=weights_dir,
        exp_id=exp_id,
        use_amp=False,
    )


def _c0_fixture(
    tmp_path: Path, model, tokenizer, token_space: TokenSpace, model_config: ModelConfig
):
    torch.manual_seed(0)
    weights_path = tmp_path / "models" / "c0" / "EXP-C0"
    save_checkpoint(model, weights_path, _train_config(tmp_path, weights_path.parent, "EXP-C0"))

    model_hash = sha256_path(weights_path)
    manifest = build_run_manifest(
        exp_id="EXP-C0",
        model_id=model_config.model_id,
        seed=42,
        config={"model": asdict(model_config), "training": {"device": "cpu"}},
        data={"split_sha256": {"test": "split-hash"}},
        weights_path=weights_path,
    )
    run_path = tmp_path / "results" / "runs" / "EXP-C0"
    run_path.mkdir(parents=True, exist_ok=True)
    manifest_path = write_run_manifest(run_path, manifest)

    results_dir = tmp_path / "results" / "adversarial"
    context = AttackContext(
        model=model,
        token_space=token_space,
        model_hash=model_hash,
        split_hash="split-hash",
        max_length=30,
        exp_id="EXP-C0-FGSM",
        source_exp_id="EXP-C0",
        results_dir=results_dir,
    )
    attack = run_attack(
        _loader(tokenizer),
        context,
        attack="fgsm",
        epsilon=0.10,
        iterations=1,
        seed=7,
    )
    attack_manifest = write_attack_run_manifest(
        results_dir,
        exp_id="EXP-C0-FGSM",
        source_exp_id="EXP-C0",
        model_hash=model_hash,
        split_hash="split-hash",
        runs=[attack.summary()],
    )
    return manifest_path, attack_manifest, weights_path, model, model_hash


def _c1_run(tmp_path: Path, model, c0_hash: str, model_config: ModelConfig):
    plasticity = PlasticityConfig(
        sparsity=0.25,
        noise_std=0.02,
        mask_ratio=0.2,
        source_exp_id="EXP-C0",
    )
    c1 = build_c1(model, plasticity, seed=42)
    weights_path = tmp_path / "models" / "c1" / "EXP-C1"
    save_checkpoint(c1.model, weights_path, _train_config(tmp_path, weights_path.parent, "EXP-C1"))
    pruning_path = save_masks(weights_path / "pruning_masks.pt", c1.pruning_masks)
    diversity_path = save_masks(weights_path / "diversity_masks.pt", c1.diversity_masks)
    write_once_json(
        weights_path / "plasticity.json",
        {
            "schema_version": 1,
            "source_exp_id": "EXP-C0",
            "source_weights_sha256": c0_hash,
            "pruning_masks_sha256": sha256_path(pruning_path),
            "diversity_masks_sha256": sha256_path(diversity_path),
        },
    )

    manifest = build_run_manifest(
        exp_id="EXP-C1",
        model_id=model_config.model_id,
        seed=42,
        config={
            "model": asdict(model_config),
            "training": {"device": "cpu", "source_exp_id": "EXP-C0"},
            "plasticity": asdict(plasticity),
        },
        data={"split_sha256": {"test": "split-hash"}},
        training={"source_exp_id": "EXP-C0"},
        weights_path=weights_path,
    )
    run_path = tmp_path / "results" / "runs" / "EXP-C1"
    run_path.mkdir(parents=True, exist_ok=True)
    return write_run_manifest(run_path, manifest)


def test_metrics_records_cover_clean_and_each_attack(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    manifest_path, attack_path, _, _, _ = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )

    records = build_metrics_records(manifest_path, attack_path)

    assert [record["attack"] for record in records] == ["None", "FGSM"]
    assert all(record["valid"] is True for record in records)
    assert all(record["status"] == "Completado" for record in records)
    assert records[0]["exp_id"] == "EXP-C0"
    assert records[1]["exp_id"] == metric_id("EXP-C0", "fgsm", 0.10, 1)
    assert records[1]["asr"] is not None
    assert records[1]["delta_auc"] == pytest.approx(records[1]["clean_auc"] - records[1]["adv_auc"])
    assert records[1]["uncertainty"]["method"] == "percentile_bootstrap"
    assert records[1]["uncertainty"]["unit"] == "group"
    assert records[1]["uncertainty"]["n_groups"] == 2
    assert len(records[1]["uncertainty"]["asr"]) == 2
    assert len(records[1]["uncertainty"]["delta_auc"]) == 2
    assert records[0]["uncertainty"] is None
    assert records[0]["baseline"]["majority_auc"] == 0.5
    expected_threshold = max(0.55, records[0]["baseline"]["random_auc"] + 0.05)
    assert records[0]["sanity_threshold"] == pytest.approx(expected_threshold)
    assert records[1]["sanity_threshold"] == pytest.approx(expected_threshold)
    assert records[0]["sanity_passed"] is (records[0]["sanity_margin"] >= 0)


def test_metrics_records_report_positive_breakdown_and_auprc(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    manifest_path, attack_path, _, _, _ = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )

    records = build_metrics_records(manifest_path, attack_path)

    for record in records:
        assert record["n_positive"] == 1
        assert (
            record["n_clean_correct_positive"] + record["n_clean_correct_negative"]
            == record["n_clean_correct"]
        )
        assert record["clean_auprc"] is not None
        assert 0.0 <= record["clean_auprc"] <= 1.0
        assert record["adv_auprc"] is not None
        assert 0.0 <= record["adv_auprc"] <= 1.0
    assert records[0]["adv_auprc"] == records[0]["clean_auprc"]


def test_metrics_records_report_attack_coverage(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    manifest_path, attack_path, _, _, _ = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )

    records = build_metrics_records(manifest_path, attack_path)

    assert records[0]["attack_coverage"] is None
    coverage = records[1]["attack_coverage"]
    assert coverage["n_examples"] == 2
    assert 1 <= coverage["n_changed_examples"] <= coverage["n_examples"]
    assert coverage["n_changed_tokens"] >= coverage["n_changed_examples"]
    assert coverage["fraction_changed_examples"] == pytest.approx(
        coverage["n_changed_examples"] / coverage["n_examples"]
    )


def test_two_attack_manifests_share_the_clean_metrics_row(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    manifest_path, first_attack_path, _, model, model_hash = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )
    results_dir = tmp_path / "results" / "adversarial"
    context = AttackContext(
        model=model,
        token_space=real_token_space,
        model_hash=model_hash,
        split_hash="split-hash",
        max_length=30,
        exp_id="EXP-C0-FGSM-2",
        source_exp_id="EXP-C0",
        results_dir=results_dir,
    )
    attack = run_attack(
        _loader(real_tokenizer),
        context,
        attack="fgsm",
        epsilon=0.05,
        iterations=1,
        seed=7,
    )
    second_attack_path = write_attack_run_manifest(
        results_dir,
        exp_id="EXP-C0-FGSM-2",
        source_exp_id="EXP-C0",
        model_hash=model_hash,
        split_hash="split-hash",
        runs=[attack.summary()],
    )

    first = build_metrics_records(manifest_path, first_attack_path)
    second = build_metrics_records(manifest_path, second_attack_path)

    assert first[0]["attack"] == "None"
    assert second[0]["attack"] == "None"
    assert first[0] == second[0]
    write_metrics_records(first, tmp_path / "metrics")
    write_metrics_records(second, tmp_path / "metrics")
    assert (tmp_path / "metrics" / "EXP-C0.json").exists()
    assert (tmp_path / "metrics" / f"{metric_id('EXP-C0', 'fgsm', 0.05, 1)}.json").exists()


def test_metrics_files_are_write_once_and_idempotent(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    manifest_path, attack_path, _, _, _ = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )
    records = build_metrics_records(manifest_path, attack_path)

    first = write_metrics_records(records, tmp_path / "metrics")
    second = write_metrics_records(records, tmp_path / "metrics")

    assert first == second
    payload = json.loads(first[0].read_text(encoding="utf-8"))
    assert payload["exp_id"] == "EXP-C0"
    assert payload["schema_version"] == 1


def test_stale_weights_do_not_publish_asr_or_delta(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    manifest_path, attack_path, weights_path, _, _ = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )
    (weights_path / "stale.txt").write_text("changed", encoding="utf-8")

    records = build_metrics_records(manifest_path, attack_path)

    assert all(record["valid"] is False for record in records)
    assert all(record["status"] == "Pendiente" for record in records)
    assert all(record["asr"] is None for record in records)
    assert all(record["delta_auc"] is None for record in records)
    assert all(record["uncertainty"] is None for record in records)
    assert all(record["sanity_threshold"] is None for record in records)
    assert "weights_changed" in records[0]["reason"]


def test_adapted_metrics_use_a_reference_loader(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    from tests.support import make_loaders

    manifest_path, attack_path, _, _, _ = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )
    reference_loader = make_loaders(tmp_path / "reference", tokenizer=real_tokenizer)["val"]

    records = build_adapted_metrics_records(
        manifest_path, attack_path, reference_loader=reference_loader
    )

    assert [record["attack"] for record in records] == ["None", "FGSM"]
    assert all(record["valid"] is True for record in records)
    assert records[0]["exp_id"].endswith("-ADAPTED")
    assert records[0]["ood_fraction_clean"] is None
    assert 0.0 <= records[1]["ood_fraction_clean"] <= 1.0
    assert 0.0 <= records[1]["activated_fraction_adv"] <= 1.0
    assert records[1]["mean_temperature_adv"] > 0.0
    assert records[1]["adaptation"]["ood_quantile"] == 0.95


def test_ensemble_metrics_combine_member_runs(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    manifest_path, attack_path, _, c0_model, c0_hash = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )
    c1_manifest = _c1_run(tmp_path, c0_model, c0_hash, model_config)

    records = build_ensemble_metrics_records([manifest_path, c1_manifest], attack_path)

    assert [record["attack"] for record in records] == ["None", "FGSM"]
    assert all(record["valid"] is True for record in records)
    assert all(record["model"] == "Ensemble" for record in records)
    assert records[0]["exp_id"].startswith("ENSEMBLE-")
    assert records[0]["run_manifest"] is None
    assert len(records[0]["member_run_manifests"]) == 2
    assert records[0]["agreement_clean"] is None
    assert 0.0 <= records[1]["agreement_clean"] <= 1.0
    assert 0.0 <= records[1]["agreement_adv"] <= 1.0
    assert records[1]["mean_std_probabilities_adv"] >= 0.0
    assert records[1]["generator_model_hash"] == c0_hash
    assert records[1]["uncertainty"]["unit"] == "group"


def test_ensemble_metrics_reject_a_tampered_member(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    manifest_path, attack_path, _, c0_model, c0_hash = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )
    c1_manifest = _c1_run(tmp_path, c0_model, c0_hash, model_config)
    (tmp_path / "models" / "c1" / "EXP-C1" / "stale.txt").write_text("changed", encoding="utf-8")

    records = build_ensemble_metrics_records([manifest_path, c1_manifest], attack_path)

    assert all(record["valid"] is False for record in records)
    assert all(record["asr"] is None for record in records)
    assert "weights_changed" in records[0]["reason"]


def test_ensemble_metrics_requires_two_members(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    manifest_path, attack_path, _, _, _ = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )

    with pytest.raises(ValueError, match="al menos dos"):
        build_ensemble_metrics_records([manifest_path], attack_path)


def test_attack_generator_mismatch_does_not_publish_metrics(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    manifest_path, attack_path, _, _, _ = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )
    payload = json.loads(attack_path.read_text(encoding="utf-8"))
    payload["model_hash"] = "a" * 64
    attack_path.write_text(json.dumps(payload), encoding="utf-8")

    records = build_metrics_records(manifest_path, attack_path)

    assert all(record["valid"] is False for record in records)
    assert "attack_generator_mismatch" in records[0]["reason"]


def test_c1_metrics_use_the_c0_attack_generator(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    _, attack_path, _, c0_model, c0_hash = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )
    c1_manifest = _c1_run(tmp_path, c0_model, c0_hash, model_config)

    records = build_metrics_records(c1_manifest, attack_path)

    assert records[0]["model"] == "C1"
    assert records[1]["attack"] == "FGSM"
    assert records[1]["generator_model_hash"] == c0_hash
    assert records[1]["asr"] is not None


def test_attack_manifest_must_reference_the_run(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    manifest_path, attack_path, _, _, _ = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )
    payload = json.loads(attack_path.read_text(encoding="utf-8"))
    payload["source_exp_id"] = "EXP-OTHER"
    attack_path.write_text(json.dumps(payload), encoding="utf-8")

    records = build_metrics_records(manifest_path, attack_path)

    assert all(record["valid"] is False for record in records)
    assert "attack_source_mismatch" in records[0]["reason"]


def test_attack_manifest_must_use_the_run_split(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    manifest_path, attack_path, _, _, _ = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )
    payload = json.loads(attack_path.read_text(encoding="utf-8"))
    payload["split_hash"] = "another-split"
    attack_path.write_text(json.dumps(payload), encoding="utf-8")

    records = build_metrics_records(manifest_path, attack_path)

    assert all(record["valid"] is False for record in records)
    assert "attack_split_mismatch" in records[0]["reason"]


def test_run_manifest_must_declare_its_test_split(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    manifest_path, attack_path, _, _, _ = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload.pop("data")
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    records = build_metrics_records(manifest_path, attack_path)

    assert all(record["valid"] is False for record in records)
    assert "missing_split_hash" in records[0]["reason"]


def _refresh_weights_hash(manifest_path: Path, weights_path: Path) -> None:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["weights"]["sha256"] = sha256_path(weights_path)
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")


def test_c1_metrics_reject_a_source_weights_mismatch(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    _, attack_path, _, c0_model, c0_hash = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )
    c1_manifest = _c1_run(tmp_path, c0_model, c0_hash, model_config)
    weights_path = tmp_path / "models" / "c1" / "EXP-C1"
    sidecar = weights_path / "plasticity.json"
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["source_weights_sha256"] = "b" * 64
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    _refresh_weights_hash(c1_manifest, weights_path)

    records = build_metrics_records(c1_manifest, attack_path)

    assert all(record["valid"] is False for record in records)
    assert "c1_source_weights_mismatch" in records[0]["reason"]


def test_c1_metrics_reject_a_missing_sidecar(
    tmp_path: Path, real_model, real_tokenizer, real_token_space, model_config
) -> None:
    _, attack_path, _, c0_model, c0_hash = _c0_fixture(
        tmp_path, real_model, real_tokenizer, real_token_space, model_config
    )
    c1_manifest = _c1_run(tmp_path, c0_model, c0_hash, model_config)
    weights_path = tmp_path / "models" / "c1" / "EXP-C1"
    (weights_path / "plasticity.json").unlink()
    _refresh_weights_hash(c1_manifest, weights_path)

    records = build_metrics_records(c1_manifest, attack_path)

    assert all(record["valid"] is False for record in records)
    assert "missing_c1_sidecar" in records[0]["reason"]
