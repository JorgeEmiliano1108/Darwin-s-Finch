"""Contract tests for temperature scaling and reliability bins (T-402)."""

from __future__ import annotations

import pytest
import torch

from darwin_ann.calibration import (
    ReliabilityBin,
    TemperatureScaler,
    fit_temperature,
    reliability_diagram,
)
from darwin_ann.metrics import compute_ece


def _dataset(n: int, *, scale: float, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 2, (n,), generator=generator)
    scores = torch.randn(n, generator=generator) + labels * 1.5
    logits = torch.stack([-scores, scores], dim=-1) * scale
    return logits, labels


def test_fit_temperature_reduces_ece_on_held_out_data() -> None:
    logits, labels = _dataset(200, scale=8.0)
    train_logits, train_labels = logits[:100], labels[:100]
    test_logits, test_labels = logits[100:], labels[100:]

    scaler = fit_temperature(train_logits, train_labels)
    before = compute_ece(test_logits, test_labels)
    after = compute_ece(scaler.calibrate(test_logits), test_labels)

    assert after < before


def test_temperature_exceeds_one_for_overconfident_logits() -> None:
    logits, labels = _dataset(200, scale=8.0)

    scaler = fit_temperature(logits, labels)

    assert isinstance(scaler, TemperatureScaler)
    assert scaler.temperature > 1.0


def test_temperature_is_below_one_for_underconfident_logits() -> None:
    logits, labels = _dataset(200, scale=0.1)

    scaler = fit_temperature(logits, labels)

    assert scaler.temperature < 1.0


def test_fit_temperature_is_deterministic() -> None:
    logits, labels = _dataset(100, scale=4.0)

    first = fit_temperature(logits, labels)
    second = fit_temperature(logits, labels)

    assert first.temperature == pytest.approx(second.temperature)


def test_calibrate_divides_by_temperature_without_mutating_input() -> None:
    logits = torch.tensor([[0.0, 2.0], [1.0, 0.0]])
    original = logits.clone()
    scaler = TemperatureScaler(temperature=2.0, n_examples=2, ece_before=0.1, ece_after=0.05)

    calibrated = scaler.calibrate(logits)

    assert torch.allclose(calibrated, logits / 2.0)
    assert torch.equal(logits, original)
    assert scaler.to_dict()["temperature"] == pytest.approx(2.0)


def test_temperature_scaler_rejects_a_non_positive_temperature() -> None:
    with pytest.raises(ValueError, match="temperature"):
        TemperatureScaler(temperature=0.0, n_examples=2, ece_before=0.1, ece_after=0.05)


def test_fit_temperature_rejects_a_single_class_split() -> None:
    with pytest.raises(ValueError, match="una sola clase"):
        fit_temperature(torch.zeros(3, 2), torch.tensor([1, 1, 1]))


def test_reliability_diagram_covers_every_example() -> None:
    logits, labels = _dataset(50, scale=3.0)

    bins = reliability_diagram(logits, labels, n_bins=10)

    assert len(bins) == 10
    assert all(isinstance(item, ReliabilityBin) for item in bins)
    assert sum(item.count for item in bins) == 50
    for item in bins:
        assert 0.0 <= item.lower <= item.upper <= 1.0
        if item.count == 0:
            assert item.confidence is None and item.accuracy is None
        else:
            assert item.confidence is not None and item.accuracy is not None
            assert 0.0 <= item.confidence <= 1.0
            assert 0.0 <= item.accuracy <= 1.0


def test_reliability_diagram_rejects_invalid_bins() -> None:
    logits = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    labels = torch.tensor([1, 0])

    with pytest.raises(ValueError, match="n_bins"):
        reliability_diagram(logits, labels, n_bins=0)
