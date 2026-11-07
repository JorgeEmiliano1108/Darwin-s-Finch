"""Native robustness metrics for Darwin-ANN (ADR-0012).

The module is pure: it takes logits and labels and returns numbers. Attack
generation, model loading and artifact IO belong to their own modules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class AttackMetrics:
    """Clean/adversarial metrics for one example set."""

    clean_auc: float
    adv_auc: float
    asr: float
    delta_auc: float
    n_clean_correct: int
    n_total: int

    def __post_init__(self) -> None:
        if not 0.0 <= self.clean_auc <= 1.0 or not 0.0 <= self.adv_auc <= 1.0:
            raise ValueError("Las AUC deben estar en [0, 1]")
        if not 0.0 <= self.asr <= 1.0:
            raise ValueError("ASR debe estar en [0, 1]")
        if self.n_clean_correct < 0 or self.n_total < 0:
            raise ValueError("Los conteos no pueden ser negativos")
        if self.n_clean_correct > self.n_total:
            raise ValueError("n_clean_correct no puede superar n_total")

    def to_dict(self) -> dict[str, float | int]:
        return {
            "clean_auc": self.clean_auc,
            "adv_auc": self.adv_auc,
            "asr": self.asr,
            "delta_auc": self.delta_auc,
            "n_clean_correct": self.n_clean_correct,
            "n_total": self.n_total,
        }


def compute_clean_auc(clean_logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Return ROC-AUC of the positive-class probability of clean logits."""

    return _auc(clean_logits, labels)


def compute_attack_metrics(
    clean_logits: torch.Tensor,
    adv_logits: torch.Tensor,
    labels: torch.Tensor,
) -> AttackMetrics:
    """Return ASR, adversarial AUC and Delta AUC for paired logits."""

    if clean_logits.shape != adv_logits.shape:
        raise ValueError("clean_logits y adv_logits deben tener la misma forma")
    labels = _labels(labels, clean_logits)
    if clean_logits.size(0) != labels.numel():
        raise ValueError("Los logits y las etiquetas no tienen el mismo número de ejemplos")

    clean_preds = clean_logits.argmax(dim=-1)
    adv_preds = adv_logits.argmax(dim=-1)
    clean_correct = clean_preds == labels
    n_clean_correct = int(clean_correct.sum().item())
    n_total = int(labels.numel())

    if n_clean_correct == 0:
        asr = 0.0
    else:
        successful = clean_correct & (adv_preds != labels)
        asr = float(successful.sum().item()) / n_clean_correct

    clean_auc = _auc(clean_logits, labels)
    adv_auc = _auc(adv_logits, labels)
    return AttackMetrics(
        clean_auc=clean_auc,
        adv_auc=adv_auc,
        asr=asr,
        delta_auc=clean_auc - adv_auc,
        n_clean_correct=n_clean_correct,
        n_total=n_total,
    )


def compute_trivial_baseline(labels: torch.Tensor, *, seed: int) -> dict[str, float | int]:
    """Return the majority and seeded-random baselines used as a sanity gate."""

    if labels.dim() != 1:
        raise ValueError("labels debe ser un vector")
    array = labels.long().numpy()
    if np.unique(array).size < 2:
        raise ValueError("Las etiquetas contienen una sola clase; no hay baseline válido")
    n_total = int(array.size)
    positive_rate = float(array.mean())
    majority_acc = max(positive_rate, 1.0 - positive_rate)
    rng = np.random.default_rng(seed)
    random_scores = rng.normal(size=n_total)
    random_auc = float(roc_auc_score(array, random_scores))
    return {
        "majority_auc": 0.5,
        "random_auc": random_auc,
        "majority_acc": majority_acc,
        "n_total": n_total,
    }


def _auc(logits: torch.Tensor, labels: torch.Tensor) -> float:
    if logits.dim() != 2 or logits.size(1) < 2:
        raise ValueError("logits debe tener forma (N, C) con C >= 2")
    labels = _labels(labels, logits)
    probabilities = torch.softmax(logits, dim=-1)[:, 1].float().numpy()
    return float(roc_auc_score(labels.numpy(), probabilities))


def _labels(labels: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    if labels.dim() != 1:
        raise ValueError("labels debe ser un vector")
    if labels.numel() != logits.size(0):
        raise ValueError("Los logits y las etiquetas no tienen el mismo número de ejemplos")
    unique = torch.unique(labels)
    if unique.numel() < 2:
        raise ValueError(
            "Las etiquetas contienen una sola clase "
            f"({unique.tolist()}); no se puede calcular ROC-AUC"
        )
    return labels.long()
