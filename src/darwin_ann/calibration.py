"""Post-hoc calibration: temperature scaling and reliability bins (T-402).

The module is pure and split-agnostic: callers fit on validation logits and
calibrate test logits. Nothing here reads a dataset or a run manifest, so a
leak can only happen if the caller passes the wrong split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from darwin_ann.metrics import DEFAULT_ECE_BINS, compute_ece

MIN_TEMPERATURE = 0.05
MAX_TEMPERATURE = 100.0


@dataclass(frozen=True)
class TemperatureScaler:
    """A fitted temperature that rescales logits without changing the ranking."""

    temperature: float
    n_examples: int
    ece_before: float
    ece_after: float

    def __post_init__(self) -> None:
        if not MIN_TEMPERATURE <= self.temperature <= MAX_TEMPERATURE:
            raise ValueError(f"temperature debe estar en [{MIN_TEMPERATURE}, {MAX_TEMPERATURE}]")
        if self.n_examples < 1:
            raise ValueError("n_examples debe ser mayor que 0")
        for name, value in (("ece_before", self.ece_before), ("ece_after", self.ece_after)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} debe estar en [0, 1]")

    def calibrate(self, logits: torch.Tensor) -> torch.Tensor:
        """Return a new tensor with ``logits / temperature``; never mutates input."""

        return logits / self.temperature

    def to_dict(self) -> dict[str, float | int]:
        return {
            "temperature": self.temperature,
            "n_examples": self.n_examples,
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
        }


@dataclass(frozen=True)
class ReliabilityBin:
    """One equal-width confidence bin of a reliability diagram."""

    lower: float
    upper: float
    count: int
    confidence: float | None
    accuracy: float | None


def fit_temperature(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    n_bins: int = DEFAULT_ECE_BINS,
    max_iter: int = 50,
) -> TemperatureScaler:
    """Fit one temperature by minimizing NLL on the given logits.

    Pass validation logits only. The returned scaler records ECE before and
    after on the same data used to fit, which is a diagnostic, not a held-out
    claim; evaluate on test to measure generalization.
    """

    labels = _validated(logits, labels, require_two_classes=True)
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins debe ser un entero mayor o igual que 1")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter debe ser un entero mayor o igual que 1")

    values = logits.detach().float()
    log_temperature = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_temperature],
        lr=0.1,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = _bounded_temperature(log_temperature)
        loss = F.cross_entropy(values / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(_bounded_temperature(log_temperature).item())

    ece_before = compute_ece(values, labels, n_bins=n_bins)
    ece_after = compute_ece(values / temperature, labels, n_bins=n_bins)
    return TemperatureScaler(
        temperature=temperature,
        n_examples=int(labels.numel()),
        ece_before=ece_before,
        ece_after=ece_after,
    )


def reliability_diagram(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    n_bins: int = DEFAULT_ECE_BINS,
) -> tuple[ReliabilityBin, ...]:
    """Return equal-width bins with count, mean confidence and mean accuracy.

    Empty bins keep ``confidence`` and ``accuracy`` as ``None`` instead of
    inventing a zero, so a plot can skip them honestly.
    """

    labels = _validated(logits, labels, require_two_classes=False)
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins debe ser un entero mayor o igual que 1")

    probabilities = torch.softmax(logits.float(), dim=-1).numpy()
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = (predictions == labels.numpy()).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_index = np.digitize(confidence, edges[1:-1], right=False)
    bins: list[ReliabilityBin] = []
    for index in range(n_bins):
        mask = bin_index == index
        count = int(mask.sum())
        bins.append(
            ReliabilityBin(
                lower=float(edges[index]),
                upper=float(edges[index + 1]),
                count=count,
                confidence=float(confidence[mask].mean()) if count else None,
                accuracy=float(correct[mask].mean()) if count else None,
            )
        )
    return tuple(bins)


def _bounded_temperature(log_temperature: torch.Tensor) -> torch.Tensor:
    return torch.exp(log_temperature).clamp(MIN_TEMPERATURE, MAX_TEMPERATURE)


def _validated(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    require_two_classes: bool,
) -> torch.Tensor:
    if logits.dim() != 2 or logits.size(1) < 2:
        raise ValueError("logits debe tener forma (N, C) con C >= 2")
    if labels.dim() != 1 or labels.numel() != logits.size(0):
        raise ValueError("Los logits y las etiquetas no tienen el mismo número de ejemplos")
    labels = labels.long()
    unique = torch.unique(labels)
    if require_two_classes and unique.numel() < 2:
        raise ValueError(
            f"Las etiquetas contienen una sola clase ({unique.tolist()}); no se puede calibrar"
        )
    return labels
