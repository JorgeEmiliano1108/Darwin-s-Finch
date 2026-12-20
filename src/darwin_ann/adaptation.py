"""Selective test-time adaptation and OOD detection (T-302 / DP4).

Both mechanisms are pure and bounded: Mahalanobis scoring never learns at
inference, and one-step TTA adjusts a single temperature inside fixed bounds.
Nothing here mutates the model or the input tensors.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class MahalanobisDetector:
    """Class-conditional Mahalanobis scorer with a calibrated threshold."""

    class_means: torch.Tensor
    precision: torch.Tensor
    threshold: float
    quantile: float

    def __post_init__(self) -> None:
        if self.class_means.dim() != 2 or self.precision.dim() != 2:
            raise ValueError("class_means y precision deben ser matrices")
        if self.class_means.size(1) != self.precision.size(0):
            raise ValueError("La dimensión de features no coincide")
        if self.precision.size(0) != self.precision.size(1):
            raise ValueError("precision debe ser cuadrada")
        if not 0.0 < self.quantile < 1.0:
            raise ValueError("quantile debe estar en (0, 1)")

    def scores(self, features: torch.Tensor) -> torch.Tensor:
        """Return the distance to the nearest class mean for each example."""

        if features.dim() != 2 or features.size(1) != self.class_means.size(1):
            raise ValueError(f"features debe tener forma (N, {self.class_means.size(1)})")
        values = features.double()
        difference = values.unsqueeze(1) - self.class_means.unsqueeze(0)
        distances = torch.einsum(
            "ncd,de,nce->nc", difference, self.precision, difference
        ).clamp_min(0.0)
        return distances.sqrt().min(dim=1).values

    def is_ood(self, features: torch.Tensor) -> torch.Tensor:
        return self.scores(features) > self.threshold


def fit_mahalanobis(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    quantile: float = 0.95,
    shrinkage: float = 1e-3,
) -> MahalanobisDetector:
    """Fit class means and a shared precision matrix from reference features."""

    if features.dim() != 2:
        raise ValueError("features debe tener forma (N, D)")
    if labels.dim() != 1 or labels.numel() != features.size(0):
        raise ValueError("labels debe tener un valor por ejemplo")
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile debe estar en (0, 1)")
    if not 0.0 <= shrinkage < 1.0:
        raise ValueError("shrinkage debe estar en [0, 1)")

    values = features.double()
    labels = labels.long()
    classes = torch.unique(labels)
    if classes.numel() < 2:
        raise ValueError("Se requieren al menos dos clases")
    means = torch.stack([values[labels == label].mean(dim=0) for label in classes])
    if any(int((labels == label).sum()) < 2 for label in classes):
        raise ValueError("Cada clase necesita al menos dos ejemplos")

    residuals = values - means[torch.searchsorted(classes, labels)]
    covariance = residuals.T @ residuals / (values.size(0) - classes.numel())
    trace = torch.trace(covariance) / covariance.size(0)
    covariance = covariance + shrinkage * trace * torch.eye(
        covariance.size(0), dtype=covariance.dtype
    )
    precision = torch.linalg.pinv(covariance)

    detector = MahalanobisDetector(
        class_means=means,
        precision=precision,
        threshold=float("inf"),
        quantile=quantile,
    )
    scores = detector.scores(values)
    threshold = float(torch.quantile(scores, quantile))
    return MahalanobisDetector(
        class_means=means,
        precision=precision,
        threshold=threshold,
        quantile=quantile,
    )


@dataclass(frozen=True)
class TTAResult:
    """Outcome of one bounded adaptation step."""

    logits: torch.Tensor
    activated: bool
    temperature: float
    entropy_before: float
    entropy_after: float


def one_step_tta(
    logits: torch.Tensor,
    *,
    lr: float = 0.05,
    min_temperature: float = 0.5,
    max_temperature: float = 2.0,
) -> TTAResult:
    """Take one entropy-minimizing step on a single temperature."""

    if logits.dim() != 2 or logits.size(1) < 2:
        raise ValueError("logits debe tener forma (N, C) con C >= 2")
    _validate_tta_params(lr, min_temperature, max_temperature)

    values = logits.detach().float()
    temperature = torch.ones((), requires_grad=True)
    before = _entropy(values)
    gradient = torch.autograd.grad(_entropy(values / temperature), temperature)[0]
    updated = float((temperature - lr * gradient).detach().clamp(min_temperature, max_temperature))
    adapted = values / updated
    return TTAResult(
        logits=adapted,
        activated=True,
        temperature=updated,
        entropy_before=float(before),
        entropy_after=float(_entropy(adapted)),
    )


def selective_tta(
    logits: torch.Tensor,
    *,
    is_ood: bool,
    confidence: float | None = None,
    confidence_threshold: float | None = None,
    lr: float = 0.05,
) -> TTAResult:
    """Adapt only when the example is OOD or the confidence is below the threshold."""

    if confidence_threshold is not None and not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold debe estar en [0, 1]")
    low_confidence = (
        confidence is not None
        and confidence_threshold is not None
        and confidence < confidence_threshold
    )
    if not is_ood and not low_confidence:
        entropy = float(_entropy(logits.detach().float()))
        return TTAResult(
            logits=logits,
            activated=False,
            temperature=1.0,
            entropy_before=entropy,
            entropy_after=entropy,
        )
    return one_step_tta(logits, lr=lr)


@dataclass(frozen=True)
class BatchTTAResult:
    """Per-example outcome of selective adaptation over a batch."""

    logits: torch.Tensor
    temperatures: torch.Tensor
    activated: torch.Tensor
    entropy_before: float
    entropy_after: float


def selective_tta_batch(
    logits: torch.Tensor,
    *,
    is_ood: torch.Tensor,
    confidence_threshold: float | None = None,
    lr: float = 0.05,
    min_temperature: float = 0.5,
    max_temperature: float = 2.0,
) -> BatchTTAResult:
    """Adapt only OOD or low-confidence rows, one bounded temperature each.

    Each row gets its own temperature from one entropy step on that row, so
    rows never influence each other's adaptation. Non-activated rows keep
    temperature exactly 1.0 and their original logits.
    """

    if logits.dim() != 2 or logits.size(1) < 2:
        raise ValueError("logits debe tener forma (N, C) con C >= 2")
    _validate_tta_params(lr, min_temperature, max_temperature)
    if confidence_threshold is not None and not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold debe estar en [0, 1]")

    values = logits.detach().float()
    flags = torch.as_tensor(is_ood, dtype=torch.bool, device=values.device)
    if flags.dim() != 1 or flags.numel() != values.size(0):
        raise ValueError("is_ood debe tener un valor por ejemplo")

    activated = flags.clone()
    if confidence_threshold is not None:
        confidence = torch.softmax(values, dim=-1).max(dim=-1).values
        activated |= confidence < confidence_threshold

    temperatures = torch.ones(values.size(0), device=values.device, dtype=values.dtype)
    if bool(activated.any()):
        per_row = torch.ones(values.size(0), device=values.device, requires_grad=True)
        entropies = _per_example_entropy(values / per_row.unsqueeze(1))
        gradient = torch.autograd.grad(entropies.sum(), per_row)[0]
        updated = (1.0 - lr * gradient).detach().clamp(min_temperature, max_temperature)
        temperatures = torch.where(activated, updated, temperatures)

    adapted = values / temperatures.unsqueeze(1)
    return BatchTTAResult(
        logits=adapted,
        temperatures=temperatures.detach().cpu(),
        activated=activated.cpu(),
        entropy_before=float(_per_example_entropy(values).mean().item()),
        entropy_after=float(_per_example_entropy(adapted).mean().item()),
    )


def _validate_tta_params(lr: float, min_temperature: float, max_temperature: float) -> None:
    if lr <= 0:
        raise ValueError("lr debe ser mayor que 0")
    if not 0.0 < min_temperature < max_temperature:
        raise ValueError("Se requiere 0 < min_temperature < max_temperature")


def _per_example_entropy(logits: torch.Tensor) -> torch.Tensor:
    probabilities = F.softmax(logits, dim=-1)
    return -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=1)


def _entropy(logits: torch.Tensor) -> torch.Tensor:
    probabilities = F.softmax(logits, dim=-1)
    return -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=1).mean()
