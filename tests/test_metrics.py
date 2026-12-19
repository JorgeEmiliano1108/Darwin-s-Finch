"""Contract tests for the native robustness metrics (ADR-0012)."""

from __future__ import annotations

import pytest
import torch

from darwin_ann.metrics import (
    AttackMetrics,
    bootstrap_attack_intervals,
    compute_attack_metrics,
    compute_auprc,
    compute_clean_auc,
    compute_ece,
    compute_trivial_baseline,
    evaluate_quality_gate,
    recall_at_fpr,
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
    assert result.asr is None
    assert result.to_dict()["asr"] is None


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


def test_bootstrap_intervals_are_seeded_bounded_and_reproducible() -> None:
    first = bootstrap_attack_intervals(CLEAN, ADVERSARIAL, LABELS, seed=7, resamples=200)
    second = bootstrap_attack_intervals(CLEAN, ADVERSARIAL, LABELS, seed=7, resamples=200)

    assert first == second
    assert first.asr is not None
    assert first.delta_auc is not None
    assert 0.0 <= first.asr[0] <= first.asr[1] <= 1.0
    assert -1.0 <= first.delta_auc[0] <= first.delta_auc[1] <= 1.0
    assert first.resamples == 200
    assert first.confidence == pytest.approx(0.95)
    payload = first.to_dict()
    assert payload["method"] == "percentile_bootstrap"
    assert payload["asr"] == list(first.asr)


def test_bootstrap_asr_is_exact_when_every_clean_prediction_is_flipped() -> None:
    flipped = torch.tensor([[0.0, 2.0], [0.0, 2.0], [2.0, 0.0], [2.0, 0.0]])

    result = bootstrap_attack_intervals(CLEAN, flipped, LABELS, seed=3, resamples=50)

    assert result.asr == (1.0, 1.0)


def test_bootstrap_does_not_invent_an_asr_interval_without_clean_correct() -> None:
    result = bootstrap_attack_intervals(-CLEAN, ADVERSARIAL, LABELS, seed=3, resamples=50)

    assert result.asr is None
    assert result.delta_auc is not None


def test_bootstrap_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="resamples"):
        bootstrap_attack_intervals(CLEAN, ADVERSARIAL, LABELS, seed=1, resamples=0)
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_attack_intervals(CLEAN, ADVERSARIAL, LABELS, seed=1, confidence=1.0)
    with pytest.raises(ValueError, match="seed"):
        bootstrap_attack_intervals(CLEAN, ADVERSARIAL, LABELS, seed=-1)


def _grouped_fixture() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    labels = torch.tensor([0, 1] * 10)
    clean = torch.stack(
        [torch.tensor([2.0, 0.0]) if label == 0 else torch.tensor([0.0, 2.0]) for label in labels]
    )
    adv = clean.clone()
    # Group "A": the attack flips every prediction. Group "B": nothing changes.
    adv[:10] = clean[:10].flip(-1)
    groups = ["A"] * 10 + ["B"] * 10
    return clean, adv, labels, groups


def test_grouped_bootstrap_resamples_groups_not_records() -> None:
    clean, adv, labels, groups = _grouped_fixture()

    record_level = bootstrap_attack_intervals(clean, adv, labels, seed=5, resamples=500)
    grouped = bootstrap_attack_intervals(clean, adv, labels, seed=5, resamples=500, groups=groups)

    # Record-level ASR is 0.5 over 20 examples, so its interval stays inside (0, 1).
    assert record_level.asr is not None
    assert 0.0 < record_level.asr[0] < record_level.asr[1] < 1.0
    # Two independent groups make the cluster interval span both extremes.
    assert grouped.asr == (0.0, 1.0)
    payload = grouped.to_dict()
    assert payload["unit"] == "group"
    assert payload["n_groups"] == 2
    assert record_level.to_dict()["unit"] == "record"
    assert record_level.to_dict()["n_groups"] is None


def test_grouped_bootstrap_is_seeded_and_carries_metadata() -> None:
    clean, adv, labels, groups = _grouped_fixture()

    first = bootstrap_attack_intervals(clean, adv, labels, seed=11, resamples=200, groups=groups)
    second = bootstrap_attack_intervals(clean, adv, labels, seed=11, resamples=200, groups=groups)

    assert first == second
    assert first.delta_auc is not None
    assert first.unit == "group"
    assert first.n_groups == 2


def test_grouped_bootstrap_rejects_invalid_groups() -> None:
    with pytest.raises(ValueError, match="grupos"):
        bootstrap_attack_intervals(CLEAN, ADVERSARIAL, LABELS, seed=1, groups=[0, 0])
    with pytest.raises(ValueError, match="dos grupos"):
        bootstrap_attack_intervals(CLEAN, ADVERSARIAL, LABELS, seed=1, groups=[0, 0, 0, 0])
    with pytest.raises(ValueError, match="grupos"):
        bootstrap_attack_intervals(
            CLEAN, ADVERSARIAL, LABELS, seed=1, groups=[0.0, 0.0, float("nan"), 1.0]
        )


def test_quality_gate_uses_the_floor_and_the_random_margin() -> None:
    floor = evaluate_quality_gate(0.60, 3, random_auc=0.50)
    assert floor.passed is True
    assert floor.threshold == pytest.approx(0.55)
    assert floor.margin == pytest.approx(0.05)

    below_floor = evaluate_quality_gate(0.54, 3, random_auc=0.50)
    assert below_floor.passed is False
    assert below_floor.margin == pytest.approx(-0.01)

    random_margin = evaluate_quality_gate(0.61, 3, random_auc=0.58)
    assert random_margin.threshold == pytest.approx(0.63)
    assert random_margin.passed is False
    assert random_margin.margin == pytest.approx(-0.02)

    no_clean_correct = evaluate_quality_gate(0.60, 0, random_auc=0.50)
    assert no_clean_correct.passed is False


def test_quality_gate_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="AUC"):
        evaluate_quality_gate(1.1, 3, random_auc=0.5)
    with pytest.raises(ValueError, match="n_clean_correct"):
        evaluate_quality_gate(0.6, -1, random_auc=0.5)


def test_auprc_is_one_for_a_perfect_ranking() -> None:
    logits = torch.tensor([[0.0, 3.0], [0.0, 2.0], [0.0, 1.0], [0.0, 0.0]])
    labels = torch.tensor([1, 1, 0, 0])

    assert compute_auprc(logits, labels) == pytest.approx(1.0)


def test_auprc_matches_a_hand_computed_average_precision() -> None:
    # Ranking 1, 0, 1, 0: AP = (1/1 + 2/3) / 2 = 5/6.
    logits = torch.tensor([[0.0, 3.0], [0.0, 2.0], [0.0, 1.0], [0.0, 0.0]])
    labels = torch.tensor([1, 0, 1, 0])

    assert compute_auprc(logits, labels) == pytest.approx(5 / 6)


def test_auprc_rejects_a_single_class_split() -> None:
    with pytest.raises(ValueError, match="una sola clase"):
        compute_auprc(torch.zeros(3, 2), torch.tensor([1, 1, 1]))


def test_ece_is_zero_when_confidence_matches_accuracy() -> None:
    # Both examples have confidence 0.5; exactly one is correct.
    logits = torch.zeros(2, 2)
    labels = torch.tensor([0, 1])

    assert compute_ece(logits, labels) == pytest.approx(0.0)


def test_ece_measures_the_confidence_gap() -> None:
    # One example with positive probability sigmoid(log 9) = 0.9, correctly
    # classified: |1.0 - 0.9| = 0.1.
    logits = torch.tensor([[0.0, float(torch.log(torch.tensor(9.0)))]])

    assert compute_ece(logits, torch.tensor([1])) == pytest.approx(0.1)


def test_ece_rejects_invalid_bins() -> None:
    logits = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    labels = torch.tensor([1, 0])

    with pytest.raises(ValueError, match="n_bins"):
        compute_ece(logits, labels, n_bins=0)


def test_recall_at_fpr_interpolates_the_roc_curve() -> None:
    # Ranking 1, 0, 1, 0: at FPR = 1 % the interpolated TPR is 0.5.
    logits = torch.tensor([[0.0, 4.0], [0.0, 1.0], [0.0, 3.0], [0.0, 0.0]])
    labels = torch.tensor([1, 1, 0, 0])

    assert recall_at_fpr(logits, labels, max_fpr=0.01) == pytest.approx(0.5)


def test_recall_at_fpr_reaches_one_at_full_fpr() -> None:
    logits = torch.tensor([[0.0, 4.0], [0.0, 1.0], [0.0, 3.0], [0.0, 0.0]])
    labels = torch.tensor([1, 1, 0, 0])

    assert recall_at_fpr(logits, labels, max_fpr=0.99) == pytest.approx(1.0)


def test_recall_at_fpr_rejects_invalid_budget() -> None:
    logits = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    labels = torch.tensor([1, 0])

    with pytest.raises(ValueError, match="max_fpr"):
        recall_at_fpr(logits, labels, max_fpr=0.0)
    with pytest.raises(ValueError, match="max_fpr"):
        recall_at_fpr(logits, labels, max_fpr=1.0)
