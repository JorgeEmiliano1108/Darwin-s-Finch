"""Deterministic ensemble combination and disagreement metrics (T-303)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class EnsembleResult:
    """Averaged logits and the disagreement across members."""

    mean_logits: torch.Tensor
    mean_probabilities: torch.Tensor
    std_probabilities: torch.Tensor
    agreement: float

    def __post_init__(self) -> None:
        if self.mean_logits.dim() != 2:
            raise ValueError("mean_logits debe tener forma (N, C)")
        if not 0.0 <= self.agreement <= 1.0:
            raise ValueError("agreement debe estar en [0, 1]")


def combine_ensemble(
    members: Sequence[torch.Tensor],
    *,
    weights: Sequence[float] | None = None,
) -> EnsembleResult:
    """Combine member logits with normalized weights.

    ``std_probabilities`` is the weighted population standard deviation of the
    member probabilities; ``agreement`` is the fraction of members whose
    argmax matches the ensemble argmax.
    """

    if not members:
        raise ValueError("members no puede estar vacío")
    shape = members[0].shape
    if members[0].dim() != 2 or len(shape) != 2:
        raise ValueError("Cada miembro debe tener forma (N, C)")
    for member in members:
        if member.shape != shape:
            raise ValueError("Todos los miembros deben tener la misma forma")

    if weights is None:
        normalized = [1.0 / len(members)] * len(members)
    else:
        if len(weights) != len(members):
            raise ValueError("weights debe tener un valor por miembro")
        values = [float(weight) for weight in weights]
        if any(weight < 0 for weight in values):
            raise ValueError("weights no puede contener valores negativos")
        total = sum(values)
        if total <= 0:
            raise ValueError("weights debe sumar más que cero")
        normalized = [weight / total for weight in values]

    logits = torch.stack([member.detach().float() for member in members])
    weight_tensor = torch.tensor(normalized, dtype=logits.dtype).view(-1, 1, 1)
    mean_logits = (logits * weight_tensor).sum(dim=0)

    probabilities = torch.softmax(logits, dim=-1)
    mean_probabilities = (probabilities * weight_tensor).sum(dim=0)
    variance = ((probabilities - mean_probabilities) ** 2 * weight_tensor).sum(dim=0)
    std_probabilities = variance.clamp_min(0.0).sqrt()

    ensemble_predictions = mean_logits.argmax(dim=-1)
    matches = [
        float((member.argmax(dim=-1) == ensemble_predictions).float().mean().item())
        for member in members
    ]
    agreement = sum(weight * value for weight, value in zip(normalized, matches, strict=True))

    return EnsembleResult(
        mean_logits=mean_logits,
        mean_probabilities=mean_probabilities,
        std_probabilities=std_probabilities,
        agreement=float(agreement),
    )


def predictive_entropy(probabilities: torch.Tensor) -> torch.Tensor:
    """Return per-example entropy of a probability matrix."""

    if probabilities.dim() != 2:
        raise ValueError("probabilities debe tener forma (N, C)")
    if not torch.allclose(probabilities.sum(dim=1), torch.ones(probabilities.size(0))):
        raise ValueError("Cada fila de probabilities debe sumar 1")
    return -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=1)


def ensemble_accuracy(
    result: EnsembleResult,
    labels: torch.Tensor,
) -> float:
    """Return the accuracy of the ensemble argmax against labels."""

    if labels.dim() != 1 or labels.numel() != result.mean_logits.size(0):
        raise ValueError("labels debe tener un valor por ejemplo")
    predictions = result.mean_logits.argmax(dim=-1)
    return float((predictions == labels.long()).float().mean().item())


def cross_entropy(result: EnsembleResult, labels: torch.Tensor) -> float:
    """Return the mean cross-entropy of the averaged probabilities."""

    if labels.dim() != 1 or labels.numel() != result.mean_probabilities.size(0):
        raise ValueError("labels debe tener un valor por ejemplo")
    return float(
        F.nll_loss(
            result.mean_probabilities.clamp_min(1e-12).log(),
            labels.long(),
        ).item()
    )
