"""Contract tests for ensemble combination (T-303)."""

from __future__ import annotations

import pytest
import torch

from darwin_ann.ensemble import (
    combine_ensemble,
    cross_entropy,
    ensemble_accuracy,
    predictive_entropy,
)


def test_identical_members_have_zero_disagreement() -> None:
    member = torch.tensor([[2.0, 0.0], [0.0, 3.0]])

    result = combine_ensemble([member, member])

    assert torch.allclose(result.mean_logits, member)
    assert torch.allclose(result.std_probabilities, torch.zeros_like(member))
    assert result.agreement == pytest.approx(1.0)


def test_disagreeing_members_increase_uncertainty() -> None:
    first = torch.tensor([[5.0, 0.0], [0.0, 5.0]])
    second = torch.tensor([[0.0, 5.0], [0.0, 5.0]])

    result = combine_ensemble([first, second])

    assert (result.std_probabilities > 0).any()
    assert result.agreement < 1.0


def test_weights_are_normalized_and_validated() -> None:
    first = torch.tensor([[4.0, 0.0]])
    second = torch.tensor([[0.0, 4.0]])

    weighted = combine_ensemble([first, second], weights=[3, 1])

    assert weighted.mean_logits[0, 0] == pytest.approx(3.0)
    assert weighted.mean_logits[0, 1] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="negativos"):
        combine_ensemble([first, second], weights=[-1, 2])
    with pytest.raises(ValueError, match="un valor por miembro"):
        combine_ensemble([first, second], weights=[1])
    with pytest.raises(ValueError, match="sumar más que cero"):
        combine_ensemble([first, second], weights=[0, 0])


def test_combine_ensemble_validates_shapes_and_empty_input() -> None:
    with pytest.raises(ValueError, match="vacío"):
        combine_ensemble([])
    with pytest.raises(ValueError, match="misma forma"):
        combine_ensemble([torch.zeros(2, 2), torch.zeros(3, 2)])
    with pytest.raises(ValueError, match="forma"):
        combine_ensemble([torch.zeros(3)])


def test_ensemble_helpers() -> None:
    result = combine_ensemble([torch.tensor([[1.0, 0.0], [0.0, 1.0]])])
    labels = torch.tensor([0, 1])

    assert ensemble_accuracy(result, labels) == pytest.approx(1.0)
    assert predictive_entropy(result.mean_probabilities).shape == (2,)
    assert cross_entropy(result, labels) >= 0.0
    with pytest.raises(ValueError, match="labels"):
        ensemble_accuracy(result, torch.tensor([0]))
    with pytest.raises(ValueError, match="sumar 1"):
        predictive_entropy(torch.tensor([[0.5, 0.4]]))
