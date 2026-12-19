"""Contract tests for selective TTA and Mahalanobis OOD detection (T-302)."""

from __future__ import annotations

import pytest
import torch

from darwin_ann.adaptation import (
    fit_mahalanobis,
    one_step_tta,
    selective_tta,
)


def _clusters() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    class0 = torch.randn(50, 4, generator=generator) * 0.1 - 2.0
    class1 = torch.randn(50, 4, generator=generator) * 0.1 + 2.0
    features = torch.cat([class0, class1])
    labels = torch.cat([torch.zeros(50, dtype=torch.long), torch.ones(50, dtype=torch.long)])
    return features, labels


def test_mahalanobis_accepts_class_centers_and_flags_far_points() -> None:
    features, labels = _clusters()

    detector = fit_mahalanobis(features, labels)

    assert not detector.is_ood(detector.class_means).any()
    assert detector.is_ood(torch.full((1, 4), 50.0)).all()


def test_mahalanobis_threshold_is_the_requested_quantile() -> None:
    features, labels = _clusters()

    detector = fit_mahalanobis(features, labels, quantile=0.9)

    scores = detector.scores(features)
    assert detector.threshold == pytest.approx(float(torch.quantile(scores, 0.9)))
    assert 0.0 < detector.threshold < float("inf")


def test_mahalanobis_is_deterministic() -> None:
    features, labels = _clusters()

    first = fit_mahalanobis(features, labels)
    second = fit_mahalanobis(features, labels)

    assert torch.equal(first.class_means, second.class_means)
    assert torch.equal(first.precision, second.precision)
    assert first.threshold == pytest.approx(second.threshold)


def test_mahalanobis_validates_inputs() -> None:
    features, labels = _clusters()

    with pytest.raises(ValueError, match="dos clases"):
        fit_mahalanobis(torch.zeros(4, 2), torch.zeros(4, dtype=torch.long))
    with pytest.raises(ValueError, match="quantile"):
        fit_mahalanobis(features, labels, quantile=1.0)
    with pytest.raises(ValueError, match="forma"):
        fit_mahalanobis(torch.zeros(4), labels)


def test_one_step_tta_is_bounded_and_does_not_increase_entropy() -> None:
    logits = torch.tensor([[2.0, 0.0], [0.2, 0.1]])
    original = logits.clone()

    result = one_step_tta(logits, lr=0.5)

    assert result.activated is True
    assert 0.5 <= result.temperature <= 2.0
    assert result.entropy_after <= result.entropy_before + 1e-6
    assert result.logits.shape == logits.shape
    assert torch.equal(logits, original)


def test_one_step_tta_is_deterministic() -> None:
    logits = torch.tensor([[2.0, 0.0], [0.2, 0.1]])

    first = one_step_tta(logits)
    second = one_step_tta(logits)

    assert first.temperature == pytest.approx(second.temperature)
    assert torch.equal(first.logits, second.logits)
    assert first.entropy_after == pytest.approx(second.entropy_after)


def test_one_step_tta_validates_inputs() -> None:
    with pytest.raises(ValueError, match="logits"):
        one_step_tta(torch.zeros(3))
    with pytest.raises(ValueError, match="lr"):
        one_step_tta(torch.zeros(2, 2), lr=0.0)
    with pytest.raises(ValueError, match="min_temperature"):
        one_step_tta(torch.zeros(2, 2), min_temperature=2.0, max_temperature=1.0)


def test_selective_tta_is_a_noop_when_confident_and_in_distribution() -> None:
    logits = torch.tensor([[2.0, 0.0]])

    result = selective_tta(logits, is_ood=False, confidence=0.9, confidence_threshold=0.5)

    assert result.activated is False
    assert result.temperature == 1.0
    assert torch.equal(result.logits, logits)


def test_selective_tta_activates_for_ood_or_low_confidence() -> None:
    logits = torch.tensor([[0.3, 0.0]])

    ood = selective_tta(logits, is_ood=True)
    uncertain = selective_tta(logits, is_ood=False, confidence=0.2, confidence_threshold=0.5)

    assert ood.activated is True
    assert uncertain.activated is True
    with pytest.raises(ValueError, match="confidence_threshold"):
        selective_tta(logits, is_ood=False, confidence=0.2, confidence_threshold=1.5)
