"""Contract tests for the native robustness metrics (ADR-0012)."""

from __future__ import annotations

import pytest
import torch

from darwin_ann.metrics import (
    AttackMetrics,
    compute_attack_metrics,
    compute_clean_auc,
    compute_trivial_baseline,
)

LABELS = torch.tensor([0, 0, 1, 1])
CLEAN = torch.tensor([[2.0, 0.0], [2.0, 0.0], [0.0, 2.0], [0.0, 2.0]])
ADVERSARIAL = torch.tensor([[0.0, 2.0], [2.0, 0.0], [0.0, 2.0], [2.0, 0.0]])


def test_clean_auc_uses_positive_class_probabilities() -> None:
    assert compute_clean_auc(CLEAN, LABELS) == pytest.approx(1.0)
    assert compute_clean_auc(torch.zeros(4, 2), LABELS) == pytest.approx(0.5)


def test_attack_metrics_restrict_asr_to_clean_correct_examples() -> None:
    result = compute_attack_metrics(CLEAN, ADVERSARIAL, LABELS)

    assert isinstance(result, AttackMetrics)
    assert result.n_total == 4
    assert result.n_clean_correct == 4
    assert result.asr == pytest.approx(0.5)
    assert result.clean_auc == pytest.approx(1.0)
    assert result.adv_auc == pytest.approx(0.5)
    assert result.delta_auc == pytest.approx(0.5)
    assert result.to_dict()["asr"] == pytest.approx(0.5)


def test_attack_metrics_without_clean_correct_does_not_invent_asr() -> None:
    result = compute_attack_metrics(-CLEAN, ADVERSARIAL, LABELS)

    assert result.n_clean_correct == 0
    assert result.asr == 0.0


def test_attack_metrics_reject_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="misma forma"):
        compute_attack_metrics(CLEAN, ADVERSARIAL[:2], LABELS)


def test_metrics_reject_a_single_class_split() -> None:
    labels = torch.zeros(4, dtype=torch.long)

    with pytest.raises(ValueError, match="una sola clase"):
        compute_clean_auc(CLEAN, labels)
    with pytest.raises(ValueError, match="una sola clase"):
        compute_trivial_baseline(labels, seed=1)


def test_trivial_baseline_is_seeded_and_uses_majority_accuracy() -> None:
    labels = torch.tensor([0, 0, 0, 1])
    first = compute_trivial_baseline(labels, seed=7)
    second = compute_trivial_baseline(labels, seed=7)
    other = compute_trivial_baseline(labels, seed=8)

    assert first == second
    assert first["majority_auc"] == 0.5
    assert first["majority_acc"] == pytest.approx(0.75)
    assert first["n_total"] == 4
    assert first["random_auc"] != other["random_auc"]
