"""Native robustness metrics for Darwin-ANN (ADR-0012).

The module is pure: it takes logits and labels and returns numbers. Attack
generation, model loading and artifact IO belong to their own modules.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_CONFIDENCE = 0.95
QUALITY_FLOOR = 0.55
QUALITY_RANDOM_MARGIN = 0.05
DEFAULT_ECE_BINS = 10
DEFAULT_MAX_FPR = 0.01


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
    """Clean/adversarial metrics for one example set.

    ``asr`` is ``None`` when the clean model has no correct prediction: the
    attack-success denominator is zero, so there is nothing to measure.
    """

    clean_auc: float
    adv_auc: float
    asr: float | None
    delta_auc: float
    n_clean_correct: int
    n_total: int

    def __post_init__(self) -> None:
        if not 0.0 <= self.clean_auc <= 1.0 or not 0.0 <= self.adv_auc <= 1.0:
            raise ValueError("Las AUC deben estar en [0, 1]")
        if self.asr is not None and not 0.0 <= self.asr <= 1.0:
            raise ValueError("ASR debe estar en [0, 1]")
        if self.n_clean_correct < 0 or self.n_total < 0:
            raise ValueError("Los conteos no pueden ser negativos")
        if self.n_clean_correct > self.n_total:
            raise ValueError("n_clean_correct no puede superar n_total")

    def to_dict(self) -> dict[str, float | int | None]:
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
    """Percentile bootstrap intervals for ASR and Delta AUC.

    ``unit`` is ``"record"`` for the naive bootstrap or ``"group"`` for the
    cluster bootstrap, where whole homology/guide groups are resampled so that
    correlated records do not inflate the effective sample size.
    """

    asr: tuple[float, float] | None
    delta_auc: tuple[float, float] | None
    resamples: int
    confidence: float
    unit: str = "record"
    n_groups: int | None = None

    def __post_init__(self) -> None:
        if self.unit not in {"record", "group"}:
            raise ValueError("unit debe ser 'record' o 'group'")
        if self.unit == "group" and (self.n_groups is None or self.n_groups < 2):
            raise ValueError("El bootstrap agrupado requiere al menos dos grupos")

    def to_dict(self) -> dict[str, object]:
        return {
            "method": "percentile_bootstrap",
            "unit": self.unit,
            "n_groups": self.n_groups,
            "resamples": self.resamples,
            "confidence": self.confidence,
            "asr": list(self.asr) if self.asr is not None else None,
            "delta_auc": list(self.delta_auc) if self.delta_auc is not None else None,
        }


def compute_clean_auc(clean_logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Return ROC-AUC of the positive-class probability of clean logits."""

    return _auc(clean_logits, labels)


def compute_auprc(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Return the area under the precision-recall curve (average precision).

    AUPRC is the primary ranking metric under class imbalance: a constant
    predictor scores at the positive rate instead of at 0.5 like ROC-AUC.
    """

    labels = _labels(labels, logits)
    return float(average_precision_score(labels.numpy(), _positive_probs(logits)))


def compute_ece(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    n_bins: int = DEFAULT_ECE_BINS,
) -> float:
    """Return the expected calibration error using equal-width confidence bins.

    Confidence is the maximum softmax probability and correctness is
    ``argmax == label``. ``ECE = sum_b (n_b / N) * |accuracy_b - confidence_b|``.
    """

    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins debe ser un entero mayor o igual que 1")

    labels = _shape_labels(labels, logits)
    probabilities = torch.softmax(logits, dim=-1).float().numpy()
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = (predictions == labels.numpy()).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_index = np.digitize(confidence, edges[1:-1], right=False)
    total = float(confidence.size)
    ece = 0.0
    for index in range(n_bins):
        mask = bin_index == index
        count = int(mask.sum())
        if count == 0:
            continue
        gap = abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
        ece += (count / total) * gap
    return float(ece)


def recall_at_fpr(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    max_fpr: float = DEFAULT_MAX_FPR,
) -> float:
    """Return the interpolated TPR at a fixed false-positive rate.

    The ROC curve is interpolated linearly, so the result is the expected
    recall when the operating point is capped at ``max_fpr``.
    """

    if not 0.0 < max_fpr < 1.0:
        raise ValueError("max_fpr debe estar en (0, 1)")

    labels = _labels(labels, logits)
    fpr, tpr, _ = roc_curve(labels.numpy(), _positive_probs(logits))
    return float(np.interp(max_fpr, fpr, tpr))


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
        asr = None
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
    groups: Sequence[object] | np.ndarray | torch.Tensor | None = None,
) -> AttackUncertainty:
    """Return paired percentile-bootstrap intervals for ASR and Delta AUC.

    Resampling is deterministic for a given ``seed``. ASR is bootstrapped over
    the clean-correct examples only, matching its denominator. Resamples with a
    single class are skipped for Delta AUC because ROC-AUC is undefined there.

    When ``groups`` is given (one identifier per example, such as the unique
    guide sequence or a fold), whole groups are resampled with replacement.
    Records inside a group are correlated, so resampling records would
    understate the interval width.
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

    group_indices, n_groups = _group_indices(groups, labels_array.size)
    rng = np.random.default_rng(seed)
    asr_interval = None
    if group_indices is None:
        correct_indices = np.flatnonzero(clean_correct)
        if correct_indices.size:
            outcomes = successful[correct_indices].astype(np.float64)
            asr_samples = np.empty(resamples, dtype=np.float64)
            for index in range(resamples):
                sample = outcomes[rng.integers(0, outcomes.size, size=outcomes.size)]
                asr_samples[index] = sample.mean()
            asr_interval = percentile_interval(asr_samples, confidence)
    else:
        group_successes = np.array([float(successful[indices].sum()) for indices in group_indices])
        group_counts = np.array([float(clean_correct[indices].sum()) for indices in group_indices])
        asr_samples = []
        for _ in range(resamples):
            picked = rng.integers(0, n_groups, size=n_groups)
            denominator = float(group_counts[picked].sum())
            if denominator == 0.0:
                continue
            asr_samples.append(float(group_successes[picked].sum()) / denominator)
        if asr_samples:
            asr_interval = percentile_interval(np.asarray(asr_samples), confidence)

    delta_samples = []
    for _ in range(resamples):
        if group_indices is None:
            indices = rng.integers(0, labels_array.size, size=labels_array.size)
        else:
            picked = rng.integers(0, n_groups, size=n_groups)
            indices = np.concatenate([group_indices[group] for group in picked])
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
        percentile_interval(np.asarray(delta_samples), confidence) if delta_samples else None
    )

    return AttackUncertainty(
        asr=asr_interval,
        delta_auc=delta_interval,
        resamples=resamples,
        confidence=confidence,
        unit="record" if group_indices is None else "group",
        n_groups=n_groups,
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


def _group_indices(
    groups: Sequence[object] | np.ndarray | torch.Tensor | None,
    n_records: int,
) -> tuple[list[np.ndarray] | None, int | None]:
    """Normalize group identifiers into per-group record indices."""

    if groups is None:
        return None, None
    array = np.asarray(groups)
    if array.ndim != 1 or array.size != n_records:
        raise ValueError("grupos debe tener un valor por registro")
    if array.dtype.kind == "f" and np.isnan(array).any():
        raise ValueError("grupos no puede contener NaN")
    try:
        _, codes = np.unique(array, return_inverse=True)
    except TypeError as exc:
        raise ValueError("grupos debe ser homogéneo y comparable") from exc
    n_groups = int(codes.max()) + 1
    if n_groups < 2:
        raise ValueError("El bootstrap agrupado requiere al menos dos grupos")
    return [np.flatnonzero(codes == index) for index in range(n_groups)], n_groups


def percentile_interval(values: np.ndarray, confidence: float) -> tuple[float, float]:
    """Return the percentile interval of a non-empty sample."""

    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence debe estar en (0, 1)")
    if values.size == 0:
        raise ValueError("values no puede estar vacío")
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(values, [alpha, 1.0 - alpha])
    return float(low), float(high)


def _positive_probs(logits: torch.Tensor) -> np.ndarray:
    if logits.dim() != 2 or logits.size(1) < 2:
        raise ValueError("logits debe tener forma (N, C) con C >= 2")
    return torch.softmax(logits, dim=-1)[:, 1].float().numpy()


def _auc(logits: torch.Tensor, labels: torch.Tensor) -> float:
    labels = _labels(labels, logits)
    return float(roc_auc_score(labels.numpy(), _positive_probs(logits)))


def _labels(labels: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    labels = _shape_labels(labels, logits)
    unique = torch.unique(labels)
    if unique.numel() < 2:
        raise ValueError(
            "Las etiquetas contienen una sola clase "
            f"({unique.tolist()}); no se puede calcular ROC-AUC"
        )
    return labels


def _shape_labels(labels: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    if labels.dim() != 1:
        raise ValueError("labels debe ser un vector")
    if labels.numel() != logits.size(0):
        raise ValueError("Los logits y las etiquetas no tienen el mismo número de ejemplos")
    return labels.long()
