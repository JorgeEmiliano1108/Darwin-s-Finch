"""Native robustness metrics for Darwin-ANN (ADR-0012).

The module is pure: it takes logits and labels and returns numbers. Attack
generation, model loading and artifact IO belong to their own modules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_CONFIDENCE = 0.95
QUALITY_FLOOR = 0.55
QUALITY_RANDOM_MARGIN = 0.05


@dataclass(frozen=True)
class QualityGate:
    """Diagnostic gate that compares clean AUC with trivial baselines."""

    passed: bool
    margin: float
    threshold: float


def evaluate_quality_gate(
    clean_auc: float,
    n_clean_correct: int,
    *,
    random_auc: float,
) -> QualityGate:
    """Return the documented clean-AUC sanity gate without altering validity."""

    if not 0.0 <= clean_auc <= 1.0 or not 0.0 <= random_auc <= 1.0:
        raise ValueError("Las AUC deben estar en [0, 1]")
    if (
        isinstance(n_clean_correct, bool)
        or not isinstance(n_clean_correct, int)
        or n_clean_correct < 0
    ):
        raise ValueError("n_clean_correct no puede ser negativo")
    threshold = max(QUALITY_FLOOR, random_auc + QUALITY_RANDOM_MARGIN)
    margin = clean_auc - threshold
    return QualityGate(
        passed=n_clean_correct > 0 and margin >= 0.0,
        margin=margin,
        threshold=threshold,
    )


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


@dataclass(frozen=True)
class AttackUncertainty:
    """Percentile bootstrap intervals for ASR and Delta AUC."""

    asr: tuple[float, float] | None
    delta_auc: tuple[float, float] | None
    resamples: int
    confidence: float

    def to_dict(self) -> dict[str, object]:
        return {
            "method": "percentile_bootstrap",
            "resamples": self.resamples,
            "confidence": self.confidence,
            "asr": list(self.asr) if self.asr is not None else None,
            "delta_auc": list(self.delta_auc) if self.delta_auc is not None else None,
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

    labels = _paired_labels(clean_logits, adv_logits, labels)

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


def bootstrap_attack_intervals(
    clean_logits: torch.Tensor,
    adv_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    seed: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
    confidence: float = BOOTSTRAP_CONFIDENCE,
) -> AttackUncertainty:
    """Return paired percentile-bootstrap intervals for ASR and Delta AUC.

    Resampling is deterministic for a given ``seed``. ASR is bootstrapped over
    the clean-correct examples only, matching its denominator. Resamples with a
    single class are skipped for Delta AUC because ROC-AUC is undefined there.
    """

    labels = _paired_labels(clean_logits, adv_logits, labels)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed debe ser un entero mayor o igual que 0")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise ValueError("resamples debe ser un entero mayor o igual que 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence debe estar en (0, 1)")

    labels_array = labels.numpy()
    clean_probs = torch.softmax(clean_logits, dim=-1)[:, 1].float().numpy()
    adv_probs = torch.softmax(adv_logits, dim=-1)[:, 1].float().numpy()
    clean_correct = clean_logits.argmax(dim=-1).numpy() == labels_array
    successful = clean_correct & (adv_logits.argmax(dim=-1).numpy() != labels_array)

    rng = np.random.default_rng(seed)
    asr_interval = None
    correct_indices = np.flatnonzero(clean_correct)
    if correct_indices.size:
        outcomes = successful[correct_indices].astype(np.float64)
        asr_samples = np.empty(resamples, dtype=np.float64)
        for index in range(resamples):
            sample = outcomes[rng.integers(0, outcomes.size, size=outcomes.size)]
            asr_samples[index] = sample.mean()
        asr_interval = _percentile_interval(asr_samples, confidence)

    delta_samples = []
    for _ in range(resamples):
        indices = rng.integers(0, labels_array.size, size=labels_array.size)
        sampled_labels = labels_array[indices]
        if np.unique(sampled_labels).size < 2:
            continue
        delta_samples.append(
            float(
                roc_auc_score(sampled_labels, clean_probs[indices])
                - roc_auc_score(sampled_labels, adv_probs[indices])
            )
        )
    delta_interval = (
        _percentile_interval(np.asarray(delta_samples), confidence) if delta_samples else None
    )

    return AttackUncertainty(
        asr=asr_interval,
        delta_auc=delta_interval,
        resamples=resamples,
        confidence=confidence,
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


def _paired_labels(
    clean_logits: torch.Tensor,
    adv_logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    if clean_logits.shape != adv_logits.shape:
        raise ValueError("clean_logits y adv_logits deben tener la misma forma")
    return _labels(labels, clean_logits)


def _percentile_interval(values: np.ndarray, confidence: float) -> tuple[float, float]:
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(values, [alpha, 1.0 - alpha])
    return float(low), float(high)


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
