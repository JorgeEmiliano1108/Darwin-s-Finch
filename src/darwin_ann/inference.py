"""Inferential statistics for paired condition comparisons (T-403).

Pure functions over paired observations: a normality screen decides between a
paired t-test and a Wilcoxon signed-rank test, effect size is Cohen's d_z, and
Holm-Bonferroni controls the family-wise error rate across hypotheses. The
acceptance thresholds of H1-H3 are pre-registered constants, not results.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import torch

from darwin_ann.metrics import percentile_interval

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_CONFIDENCE = 0.95
NORMALITY_ALPHA = 0.05
EXACT_WILCOXON_MAX_N = 16
MIN_NORMALITY_SAMPLE = 4


class Verdict(StrEnum):
    """Three-state verdict used by the thesis for H1-H3."""

    SUPPORTED = "Se apoya"
    NOT_SUPPORTED = "No se apoya"
    INCONCLUSIVE = "No concluyente"


@dataclass(frozen=True)
class PairedComparison:
    """Result of comparing two paired conditions."""

    method: str
    statistic: float
    p_value: float
    effect_size: float
    mean_difference: float
    ci: tuple[float, float]
    n: int
    normal: bool

    def __post_init__(self) -> None:
        if self.method not in {"paired_t", "wilcoxon"}:
            raise ValueError("method debe ser 'paired_t' o 'wilcoxon'")
        if not 0.0 <= self.p_value <= 1.0:
            raise ValueError("p_value debe estar en [0, 1]")
        if self.n < 1:
            raise ValueError("n debe ser mayor que 0")
        if self.ci[0] > self.ci[1]:
            raise ValueError("El intervalo debe estar ordenado")

    def to_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "statistic": self.statistic,
            "p_value": self.p_value,
            "effect_size": self.effect_size,
            "mean_difference": self.mean_difference,
            "ci": list(self.ci),
            "n": self.n,
            "normal": self.normal,
        }


@dataclass(frozen=True)
class HolmResult:
    """One hypothesis after Holm-Bonferroni correction."""

    label: str
    p_value: float
    adjusted_p: float
    rejected: bool
    rank: int


@dataclass(frozen=True)
class AcceptanceThreshold:
    """Pre-registered acceptance criteria for one hypothesis."""

    hypothesis: str
    criterion: str
    max_p_value: float | None = 0.05
    max_adjusted_p: float | None = None
    min_clean_auc_margin: float | None = None
    min_auprc_margin: float | None = None
    max_ece_margin: float | None = None
    min_delta_delta_auc: float | None = None
    max_asr: float | None = None
    max_asr_ratio: float | None = None


H1_THRESHOLD = AcceptanceThreshold(
    hypothesis="H1",
    criterion=(
        "AUC limpio de C1 >= C0 - 0.01 y AUPRC/ECE de C1 mejores que C0, "
        "con significancia estadistica"
    ),
    min_clean_auc_margin=-0.01,
    min_auprc_margin=0.0,
    max_ece_margin=0.0,
)

H2_THRESHOLD = AcceptanceThreshold(
    hypothesis="H2",
    criterion=(
        "ASR de C1 <= 0.80 * ASR de C0 bajo PGD, DeltaDeltaAUC >= 0.05 frente a C0 "
        "y a las defensas estaticas, sin degradar el AUC limpio"
    ),
    min_delta_delta_auc=0.05,
    max_asr_ratio=0.80,
    min_clean_auc_margin=-0.01,
)

H3_THRESHOLD = AcceptanceThreshold(
    hypothesis="H3",
    criterion=(
        "Mejora aislable de cada modulo frente a su ablacion con p corregida <= 0.05 "
        "y AUC limpio >= C0 - 0.01"
    ),
    max_p_value=None,
    max_adjusted_p=0.05,
    min_clean_auc_margin=-0.01,
)


@dataclass(frozen=True)
class HypothesisEvidence:
    """Observed evidence; missing values stay ``None`` (no invented numbers)."""

    p_value: float | None = None
    adjusted_p: float | None = None
    clean_auc_margin: float | None = None
    auprc_margin: float | None = None
    ece_margin: float | None = None
    delta_delta_auc: float | None = None
    asr: float | None = None
    asr_c0: float | None = None


@dataclass(frozen=True)
class HypothesisVerdict:
    """Verdict plus the reasons and the evidence that produced it."""

    hypothesis: str
    verdict: Verdict
    criteria_met: bool | None
    p_value: float | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "hypothesis": self.hypothesis,
            "verdict": self.verdict.value,
            "criteria_met": self.criteria_met,
            "p_value": self.p_value,
            "reasons": list(self.reasons),
        }


def jarque_bera_p_value(values: Sequence[float] | torch.Tensor) -> float:
    """Return the Jarque-Bera p-value using the exact chi-square(2) tail.

    ``JB = n/6 * (S^2 + (K - 3)^2 / 4)`` and ``P(X > JB) = exp(-JB / 2)`` for
    two degrees of freedom. Requires at least four observations.
    """

    array = _as_array(values)
    n = int(array.size)
    if n < MIN_NORMALITY_SAMPLE:
        raise ValueError(f"n debe ser al menos {MIN_NORMALITY_SAMPLE} para Jarque-Bera")

    centered = array - array.mean()
    m2 = float(np.mean(centered**2))
    if m2 == 0.0:
        return 0.0
    skewness = float(np.mean(centered**3)) / m2**1.5
    kurtosis = float(np.mean(centered**4)) / m2**2
    statistic = n / 6.0 * (skewness**2 + (kurtosis - 3.0) ** 2 / 4.0)
    return float(math.exp(-statistic / 2.0))


def paired_t_p_value(
    before: Sequence[float] | torch.Tensor,
    after: Sequence[float] | torch.Tensor,
) -> float:
    """Return the two-sided paired t-test p-value (exact t distribution)."""

    differences = _paired_differences(before, after)
    n = int(differences.size)
    if n < 2:
        raise ValueError("El t-test pareado requiere al menos 2 pares")
    deviation = float(differences.std(ddof=1))
    if deviation == 0.0:
        raise ValueError("La desviación de las diferencias es cero; el t-test no está definido")
    statistic = float(differences.mean()) / (deviation / math.sqrt(n))
    return _student_t_two_sided(float(abs(statistic)), n - 1)


def wilcoxon_signed_rank_p_value(
    before: Sequence[float] | torch.Tensor,
    after: Sequence[float] | torch.Tensor,
) -> float:
    """Return the two-sided Wilcoxon signed-rank p-value.

    Exact sign-flip enumeration for ``n <= 16``; normal approximation with tie
    correction and continuity correction beyond that. Zero differences are
    discarded, as the test requires.
    """

    differences = _paired_differences(before, after)
    differences = differences[differences != 0.0]
    n = int(differences.size)
    if n == 0:
        raise ValueError("Todas las diferencias son cero; el test no está definido")

    ranks = _average_ranks(np.abs(differences))
    w_plus = float(ranks[differences > 0].sum())
    total = float(ranks.sum())
    statistic = min(w_plus, total - w_plus)

    if n <= EXACT_WILCOXON_MAX_N:
        extreme = 0
        for mask in range(1 << n):
            permuted = sum(ranks[index] for index in range(n) if mask >> index & 1)
            if min(permuted, total - permuted) <= statistic + 1e-12:
                extreme += 1
        return extreme / float(1 << n)

    mean = n * (n + 1) / 4.0
    _, counts = np.unique(np.abs(differences), return_counts=True)
    tie_correction = float(np.sum(counts**3 - counts)) / 48.0
    variance = n * (n + 1) * (2 * n + 1) / 24.0 - tie_correction
    if variance <= 0.0:
        raise ValueError("La varianza del estadístico es cero; el test no está definido")
    z_value = (w_plus - mean - math.copysign(0.5, w_plus - mean)) / math.sqrt(variance)
    return 2.0 * (1.0 - _normal_cdf(abs(z_value)))


def paired_comparison(
    before: Sequence[float] | torch.Tensor,
    after: Sequence[float] | torch.Tensor,
    *,
    seed: int,
    alpha: float = NORMALITY_ALPHA,
    resamples: int = BOOTSTRAP_RESAMPLES,
    confidence: float = BOOTSTRAP_CONFIDENCE,
) -> PairedComparison:
    """Compare paired observations, choosing the test from a normality screen.

    Jarque-Bera on the paired differences decides between the paired t-test and
    the Wilcoxon signed-rank test. The confidence interval is a seeded
    percentile bootstrap of the mean difference (ADR-0015).
    """

    differences = _paired_differences(before, after)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha debe estar en (0, 1)")

    n = int(differences.size)
    normal = n >= MIN_NORMALITY_SAMPLE and jarque_bera_p_value(differences) >= alpha
    if normal:
        p_value = paired_t_p_value(before, after)
        deviation = float(differences.std(ddof=1))
        statistic = float(differences.mean()) / (deviation / math.sqrt(n))
        method = "paired_t"
    else:
        p_value = wilcoxon_signed_rank_p_value(before, after)
        ranks = _average_ranks(np.abs(differences))
        w_plus = float(ranks[differences > 0].sum())
        statistic = min(w_plus, float(ranks.sum()) - w_plus)
        method = "wilcoxon"

    return PairedComparison(
        method=method,
        statistic=statistic,
        p_value=p_value,
        effect_size=_cohens_dz(differences),
        mean_difference=float(differences.mean()),
        ci=mean_ci(differences, seed=seed, resamples=resamples, confidence=confidence),
        n=n,
        normal=normal,
    )


def mean_ci(
    values: Sequence[float] | torch.Tensor,
    *,
    seed: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
    confidence: float = BOOTSTRAP_CONFIDENCE,
) -> tuple[float, float]:
    """Return a seeded percentile-bootstrap confidence interval of the mean."""

    array = _as_array(values)
    if array.size == 0:
        raise ValueError("values no puede estar vacío")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed debe ser un entero mayor o igual que 0")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise ValueError("resamples debe ser un entero mayor o igual que 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence debe estar en (0, 1)")

    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sample = array[rng.integers(0, array.size, size=array.size)]
        means[index] = sample.mean()
    return percentile_interval(means, confidence)


def holm_bonferroni(
    p_values: Sequence[float],
    *,
    labels: Sequence[str] | None = None,
    alpha: float = 0.05,
) -> tuple[HolmResult, ...]:
    """Return Holm-Bonferroni adjusted p-values in the original order."""

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha debe estar en (0, 1)")
    values = [float(value) for value in p_values]
    if any(not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("Cada p debe estar en [0, 1]")
    if labels is None:
        labels = [f"H{index + 1}" for index in range(len(values))]
    if len(labels) != len(values):
        raise ValueError("labels debe tener la misma longitud que p_values")

    m = len(values)
    order = sorted(range(m), key=lambda index: values[index])
    adjusted = [0.0] * m
    ranks = [0] * m
    running = 0.0
    for position, index in enumerate(order):
        candidate = (m - position) * values[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
        ranks[index] = position + 1

    return tuple(
        HolmResult(
            label=labels[index],
            p_value=values[index],
            adjusted_p=adjusted[index],
            rejected=adjusted[index] <= alpha,
            rank=ranks[index],
        )
        for index in range(m)
    )


def hypothesis_verdict(
    threshold: AcceptanceThreshold,
    evidence: HypothesisEvidence,
) -> HypothesisVerdict:
    """Apply one pre-registered threshold to the available evidence."""

    missing: list[str] = []
    scientific: list[bool] = []
    if threshold.min_clean_auc_margin is not None:
        if evidence.clean_auc_margin is None:
            missing.append("clean_auc_margin")
        else:
            scientific.append(evidence.clean_auc_margin >= threshold.min_clean_auc_margin)
    if threshold.min_auprc_margin is not None:
        if evidence.auprc_margin is None:
            missing.append("auprc_margin")
        else:
            scientific.append(evidence.auprc_margin >= threshold.min_auprc_margin)
    if threshold.max_ece_margin is not None:
        if evidence.ece_margin is None:
            missing.append("ece_margin")
        else:
            scientific.append(evidence.ece_margin <= threshold.max_ece_margin)
    if threshold.min_delta_delta_auc is not None:
        if evidence.delta_delta_auc is None:
            missing.append("delta_delta_auc")
        else:
            scientific.append(evidence.delta_delta_auc >= threshold.min_delta_delta_auc)
    if threshold.max_asr is not None:
        if evidence.asr is None:
            missing.append("asr")
        else:
            scientific.append(evidence.asr <= threshold.max_asr)
    if threshold.max_asr_ratio is not None:
        if evidence.asr is None or evidence.asr_c0 is None:
            missing.append("asr/asr_c0")
        else:
            scientific.append(evidence.asr <= threshold.max_asr_ratio * evidence.asr_c0)
    if threshold.max_p_value is not None and evidence.p_value is None:
        missing.append("p_value")
    if threshold.max_adjusted_p is not None and evidence.adjusted_p is None:
        missing.append("adjusted_p")

    if missing:
        return HypothesisVerdict(
            hypothesis=threshold.hypothesis,
            verdict=Verdict.INCONCLUSIVE,
            criteria_met=None,
            p_value=evidence.p_value,
            reasons=tuple(f"Falta evidencia: {name}" for name in missing),
        )

    significance_checks: list[bool] = []
    if threshold.max_p_value is not None:
        significance_checks.append(evidence.p_value <= threshold.max_p_value)
    if threshold.max_adjusted_p is not None:
        significance_checks.append(evidence.adjusted_p <= threshold.max_adjusted_p)
    significant = all(significance_checks)
    criteria_met = all(scientific)
    if criteria_met and significant:
        verdict = Verdict.SUPPORTED
    elif not criteria_met and significant:
        verdict = Verdict.NOT_SUPPORTED
    else:
        verdict = Verdict.INCONCLUSIVE

    return HypothesisVerdict(
        hypothesis=threshold.hypothesis,
        verdict=verdict,
        criteria_met=criteria_met,
        p_value=evidence.p_value,
        reasons=(threshold.criterion,),
    )


def _paired_differences(
    before: Sequence[float] | torch.Tensor,
    after: Sequence[float] | torch.Tensor,
) -> np.ndarray:
    first = _as_array(before)
    second = _as_array(after)
    if first.size != second.size:
        raise ValueError("before y after deben tener el mismo número de pares")
    if first.size == 0:
        raise ValueError("No hay pares para comparar")
    return second - first


def _as_array(values: Sequence[float] | torch.Tensor) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        array = values.detach().cpu().double().numpy().reshape(-1)
    else:
        array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("values debe ser un vector")
    if not np.all(np.isfinite(array)):
        raise ValueError("values no puede contener NaN o infinito")
    return array


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=np.float64)
    sorted_values = values[order]
    index = 0
    while index < values.size:
        stop = index
        while stop + 1 < values.size and sorted_values[stop + 1] == sorted_values[index]:
            stop += 1
        average = (index + stop) / 2.0 + 1.0
        ranks[order[index : stop + 1]] = average
        index = stop + 1
    return ranks


def _cohens_dz(differences: np.ndarray) -> float:
    deviation = float(differences.std(ddof=1)) if differences.size > 1 else 0.0
    mean = float(differences.mean())
    if deviation == 0.0:
        return 0.0 if mean == 0.0 else math.copysign(math.inf, mean)
    return mean / deviation


def _normal_cdf(value: float) -> float:
    return 0.5 * math.erfc(-value / math.sqrt(2.0))


def _student_t_two_sided(t_value: float, degrees: int) -> float:
    if degrees < 1:
        raise ValueError("degrees debe ser mayor o igual que 1")
    return _regularized_beta(degrees / 2.0, 0.5, degrees / (degrees + t_value**2))


def _regularized_beta(a: float, b: float, x: float) -> float:
    if not 0.0 <= x <= 1.0:
        raise ValueError("x debe estar en [0, 1]")
    if x == 0.0 or x == 1.0:
        return x
    log_term = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    term = math.exp(log_term)
    if x < (a + 1.0) / (a + b + 2.0):
        return term * _beta_continued_fraction(a, b, x) / a
    return 1.0 - term * _beta_continued_fraction(b, a, 1.0 - x) / b


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    max_iterations = 200
    epsilon = 3.0e-14
    tiny = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for iteration in range(1, max_iterations + 1):
        double = 2 * iteration
        numerator = iteration * (b - iteration) * x / ((qam + double) * (a + double))
        d = 1.0 + numerator * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + numerator / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        numerator = -(a + iteration) * (qab + iteration) * x / ((a + double) * (qap + double))
        d = 1.0 + numerator * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + numerator / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            break
    return h
