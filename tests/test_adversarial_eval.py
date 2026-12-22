"""Contract tests for C1 evaluation over C0 adversarial artifacts (ADR-0004)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from darwin_ann.adaptation import fit_mahalanobis
from darwin_ann.adversarial_eval import (
    evaluate_adapted_on_c0_attacks,
    evaluate_ensemble_on_c0_attacks,
    evaluate_on_c0_attacks,
)
from darwin_ann.artifacts import sha256_file, write_once_json
from darwin_ann.attack import (
    AttackContext,
    load_cached_examples,
    run_attack,
    write_attack_run_manifest,
)
from darwin_ann.config import PlasticityConfig
from darwin_ann.model import predict_logits
from darwin_ann.plasticity import build_c1
from darwin_ann.tokenization import TokenSpace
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


def _c0_attacks(tmp_path: Path, model, tokenizer, token_space: TokenSpace):
    torch.manual_seed(0)
    results_dir = tmp_path / "adversarial"
    context = AttackContext(
        model=model,
        token_space=token_space,
        model_hash="c0-model-hash",
        split_hash="split-hash",
        max_length=30,
        exp_id="EXP-C0-FGSM",
        source_exp_id="EXP-C0",
        results_dir=results_dir,
    )
    result = run_attack(
        _loader(tokenizer),
        context,
        attack="fgsm",
        epsilon=0.10,
        iterations=1,
        seed=7,
    )
    manifest = write_attack_run_manifest(
        results_dir,
        exp_id="EXP-C0-FGSM",
        source_exp_id="EXP-C0",
        model_hash=context.model_hash,
        split_hash=context.split_hash,
        runs=[result.summary()],
    )
    return model, results_dir, manifest, result


def test_c1_evaluates_the_same_cached_examples(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    c0, results_dir, manifest_path, attack = _c0_attacks(
        tmp_path, real_model, real_tokenizer, real_token_space
    )
    c1 = build_c1(
        c0,
        PlasticityConfig(sparsity=0.25, noise_std=0.02, mask_ratio=0.2),
        seed=11,
    ).model
    artifact = results_dir / f"{attack.cache_key}.pt"
    artifact_hash = sha256_file(artifact)

    evaluations = evaluate_on_c0_attacks(c1, manifest_path)

    assert len(evaluations) == 1
    evaluation = evaluations[0]
    assert evaluation.attack == "fgsm"
    assert evaluation.cache_key == attack.cache_key
    assert evaluation.n_examples == 2
    assert evaluation.groups == ("ACGTACGTACGTACGTACGT", "TTTTACGTACGTACGTACGT")
    assert torch.equal(evaluation.labels, attack.labels)

    examples = load_cached_examples(
        results_dir,
        attack.cache_key,
        expected_model_hash="c0-model-hash",
        expected_split_hash="split-hash",
    )
    expected = predict_logits(c1, examples.adv_input_ids, examples.attention_mask)
    assert torch.allclose(evaluation.adv_logits, expected, atol=1e-6)
    assert sha256_file(artifact) == artifact_hash
    assert not (results_dir / "attack_runs" / "EXP-C1.json").exists()


def test_adapted_evaluation_applies_selective_tta(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    c0, _, manifest_path, attack = _c0_attacks(
        tmp_path, real_model, real_tokenizer, real_token_space
    )
    generator = torch.Generator().manual_seed(0)
    hidden = real_model.config.hidden_size
    reference_features = torch.cat(
        [
            torch.randn(20, hidden, generator=generator) * 0.1 - 2.0,
            torch.randn(20, hidden, generator=generator) * 0.1 + 2.0,
        ]
    )
    reference_labels = torch.cat(
        [torch.zeros(20, dtype=torch.long), torch.ones(20, dtype=torch.long)]
    )
    detector = fit_mahalanobis(reference_features, reference_labels)

    evaluations = evaluate_adapted_on_c0_attacks(c0, manifest_path, detector=detector)

    assert len(evaluations) == 1
    evaluation = evaluations[0]
    assert evaluation.cache_key == attack.cache_key
    assert evaluation.labels.tolist() == [0, 1]
    assert evaluation.clean_logits.shape == (2, 2)
    assert 0.0 <= evaluation.ood_fraction_clean <= 1.0
    assert 0.0 <= evaluation.ood_fraction_adv <= 1.0
    assert evaluation.activated_fraction_clean == evaluation.ood_fraction_clean
    assert evaluation.activated_fraction_adv == evaluation.ood_fraction_adv
    assert evaluation.mean_temperature_clean > 0.0
    assert evaluation.mean_temperature_adv > 0.0


def test_ensemble_evaluation_combines_member_logits(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    c0, results_dir, manifest_path, attack = _c0_attacks(
        tmp_path, real_model, real_tokenizer, real_token_space
    )
    c1 = build_c1(
        c0,
        PlasticityConfig(sparsity=0.25, noise_std=0.02, mask_ratio=0.2),
        seed=11,
    ).model

    evaluations = evaluate_ensemble_on_c0_attacks([c0, c1], manifest_path)

    assert len(evaluations) == 1
    evaluation = evaluations[0]
    assert evaluation.cache_key == attack.cache_key
    assert evaluation.labels.tolist() == [0, 1]
    assert evaluation.groups == ("ACGTACGTACGTACGTACGT", "TTTTACGTACGTACGTACGT")
    assert 0.0 <= evaluation.agreement_clean <= 1.0
    assert 0.0 <= evaluation.agreement_adv <= 1.0
    examples = load_cached_examples(results_dir, attack.cache_key)
    expected_clean = (
        predict_logits(c0, examples.clean_input_ids, examples.attention_mask)
        + predict_logits(c1, examples.clean_input_ids, examples.attention_mask)
    ) / 2
    expected_adv = (
        predict_logits(c0, examples.adv_input_ids, examples.attention_mask)
        + predict_logits(c1, examples.adv_input_ids, examples.attention_mask)
    ) / 2
    assert torch.allclose(evaluation.clean_logits, expected_clean, atol=1e-6)
    assert torch.allclose(evaluation.adv_logits, expected_adv, atol=1e-6)


def test_ensemble_evaluation_requires_two_members(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    c0, _, manifest_path, _ = _c0_attacks(tmp_path, real_model, real_tokenizer, real_token_space)

    with pytest.raises(ValueError, match="al menos dos"):
        evaluate_ensemble_on_c0_attacks([c0], manifest_path)


def test_cached_examples_carry_record_and_guide_identity(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    _, results_dir, _, attack = _c0_attacks(tmp_path, real_model, real_tokenizer, real_token_space)

    examples = load_cached_examples(results_dir, attack.cache_key)

    assert examples.record_ids == ("R0", "R1")
    assert examples.guide_seqs == ("ACGTACGTACGTACGTACGT", "TTTTACGTACGTACGTACGT")
    assert examples.n_examples == 2


def test_cache_without_record_identity_is_rejected(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    _, results_dir, _, attack = _c0_attacks(tmp_path, real_model, real_tokenizer, real_token_space)
    artifact = results_dir / f"{attack.cache_key}.pt"
    manifest = results_dir / f"{attack.cache_key}.json"
    payload = torch.load(artifact, map_location="cpu", weights_only=True)
    del payload["record_id"]
    torch.save(payload, artifact)
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    metadata["artifact_sha256"] = sha256_file(artifact)
    manifest.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="record_id"):
        load_cached_examples(results_dir, attack.cache_key)


def test_c1_evaluation_rejects_an_artifact_from_another_model(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    _, results_dir, _, attack = _c0_attacks(tmp_path, real_model, real_tokenizer, real_token_space)

    with pytest.raises(ValueError, match="otro modelo"):
        load_cached_examples(
            results_dir,
            attack.cache_key,
            expected_model_hash="different-model",
        )


def test_c1_evaluation_rejects_an_artifact_from_another_split(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    _, results_dir, _, attack = _c0_attacks(tmp_path, real_model, real_tokenizer, real_token_space)

    with pytest.raises(ValueError, match="otro split"):
        load_cached_examples(
            results_dir,
            attack.cache_key,
            expected_split_hash="different-split",
        )


def test_c1_evaluation_rejects_a_manifest_without_runs(tmp_path: Path, real_model) -> None:
    path = write_once_json(
        tmp_path / "attack_runs" / "EXP-EMPTY.json",
        {
            "schema_version": 1,
            "exp_id": "EXP-EMPTY",
            "source_exp_id": "EXP-C0",
            "model_hash": "m",
            "split_hash": "s",
            "runs": [],
        },
    )

    with pytest.raises(ValueError, match="no contiene ataques"):
        evaluate_on_c0_attacks(real_model, path)


def test_c1_evaluation_requires_the_manifest(tmp_path: Path, real_model) -> None:
    with pytest.raises(FileNotFoundError, match="manifiesto"):
        evaluate_on_c0_attacks(
            real_model,
            tmp_path / "absent.json",
        )


def test_tampered_artifact_is_rejected(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    _, results_dir, _, attack = _c0_attacks(tmp_path, real_model, real_tokenizer, real_token_space)
    artifact = results_dir / f"{attack.cache_key}.pt"
    payload = torch.load(artifact, map_location="cpu", weights_only=True)
    payload["adv_input_ids"][0, 0] = 1
    torch.save(payload, artifact)

    with pytest.raises(ValueError, match="no coincide con su manifiesto"):
        load_cached_examples(results_dir, attack.cache_key)


def test_manifest_schema_is_validated(tmp_path: Path, real_model) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema_version": 99, "runs": []}), encoding="utf-8")

    with pytest.raises(ValueError, match="esquema"):
        evaluate_on_c0_attacks(real_model, path)
