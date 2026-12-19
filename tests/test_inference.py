"""Contract tests for inferential statistics (T-403)."""

from __future__ import annotations

import math

import pytest
import torch

from darwin_ann.inference import (
    H1_THRESHOLD,
    H2_THRESHOLD,
    H3_THRESHOLD,
    HypothesisEvidence,
    PairedComparison,
    Verdict,
    holm_bonferroni,
    hypothesis_verdict,
    jarque_bera_p_value,
    mean_ci,
    paired_comparison,
    paired_t_p_value,
    wilcoxon_signed_rank_p_value,
)

NORMAL_DIFFERENCES = [0.8, 1.1, 0.9, 1.4, 1.0, 1.2, 0.7, 1.3, 1.05, 0.95]
SKEWED_DIFFERENCES = [0.1, 0.2, 0.15, 0.3, 0.25, 0.05, 0.2, 0.1, 0.15, 8.0]


def test_jarque_bera_accepts_a_normal_sample() -> None:
    generator = torch.Generator().manual_seed(3)
    sample = torch.randn(200, generator=generator).tolist()

    assert jarque_bera_p_value(sample) > 0.05


def test_jarque_bera_rejects_a_skewed_sample() -> None:
    sample = [0.1] * 50 + [10.0]

    assert jarque_bera_p_value(sample) < 0.05


def test_jarque_bera_rejects_small_samples() -> None:
    with pytest.raises(ValueError, match="n"):
        jarque_bera_p_value([1.0, 2.0, 3.0])


def test_paired_t_p_value_is_exact_for_a_known_reference_point() -> None:
    # n = 3, differences [1, 2, 3] -> t = 2 / (1 / sqrt(3)) = 3.4641, df = 2.
    # For df = 2 the two-sided p-value is 1 - t / sqrt(t^2 + 2).
    expected = 1.0 - 3.4641016151377544 / math.sqrt(14.0)

    assert paired_t_p_value([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]) == pytest.approx(expected)


def test_paired_t_p_value_rejects_a_constant_zero_difference() -> None:
    with pytest.raises(ValueError, match="desviación"):
        paired_t_p_value([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])


def test_wilcoxon_exact_p_value_with_all_positive_differences() -> None:
    # n = 5, all positive: two of 32 sign assignments are that extreme.
    assert wilcoxon_signed_rank_p_value([0.0] * 5, [1.0, 2.0, 3.0, 4.0, 5.0]) == pytest.approx(
        2 / 32
    )


def test_wilcoxon_discards_zero_differences() -> None:
    # Differences [0, 1, 2, 3] -> n = 3, all positive: 2 of 8 sign flips.
    p_value = wilcoxon_signed_rank_p_value([0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 4.0, 6.0])

    assert p_value == pytest.approx(2 / 8)


def test_paired_comparison_chooses_the_t_test_for_normal_differences() -> None:
    before = [0.0] * len(NORMAL_DIFFERENCES)
    result = paired_comparison(before, NORMAL_DIFFERENCES, seed=0)

    assert isinstance(result, PairedComparison)
    assert result.method == "paired_t"
    assert result.normal is True
    assert result.p_value < 0.001
    assert result.effect_size > 1.0
    assert result.ci[0] < result.mean_difference < result.ci[1]
    assert result.to_dict()["method"] == "paired_t"


def test_paired_comparison_chooses_wilcoxon_for_skewed_differences() -> None:
    before = [0.0] * len(SKEWED_DIFFERENCES)
    result = paired_comparison(before, SKEWED_DIFFERENCES, seed=0)

    assert result.method == "wilcoxon"
    assert result.normal is False


def test_paired_comparison_is_deterministic() -> None:
    before = [0.0] * len(NORMAL_DIFFERENCES)
    first = paired_comparison(before, NORMAL_DIFFERENCES, seed=5)
    second = paired_comparison(before, NORMAL_DIFFERENCES, seed=5)

    assert first.to_dict() == second.to_dict()


def test_mean_ci_is_degenerate_for_a_constant_sample() -> None:
    low, high = mean_ci([2.5] * 10, seed=0)

    assert low == pytest.approx(2.5)
    assert high == pytest.approx(2.5)


def test_mean_ci_is_seeded_and_ordered() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 10.0]
    first = mean_ci(values, seed=1)
    second = mean_ci(values, seed=1)

    assert first == second
    assert first[0] <= first[1]


def test_holm_bonferroni_controls_family_wise_error() -> None:
    results = holm_bonferroni([0.01, 0.04, 0.03], labels=["H1", "H2", "H3"])

    assert [item.label for item in results] == ["H1", "H2", "H3"]
    assert [item.adjusted_p for item in results] == pytest.approx([0.03, 0.06, 0.06])
    assert [item.rejected for item in results] == [True, False, False]
    assert [item.rank for item in results] == [1, 3, 2]


def test_holm_bonferroni_never_reduces_an_adjusted_p_value() -> None:
    results = holm_bonferroni([0.2, 0.9, 0.5])

    assert all(item.adjusted_p >= item.p_value for item in results)


def test_holm_bonferroni_rejects_invalid_p_values() -> None:
    with pytest.raises(ValueError, match="p"):
        holm_bonferroni([0.5, 1.2])


def test_thresholds_are_distinct_and_named() -> None:
    assert [H1_THRESHOLD.hypothesis, H2_THRESHOLD.hypothesis, H3_THRESHOLD.hypothesis] == [
        "H1",
        "H2",
        "H3",
    ]


def test_every_declared_criterion_has_its_enforced_field() -> None:
    # Each number written in the criterion text must exist as a field, so the
    # prose and the executable pre-registration cannot drift apart.
    assert H1_THRESHOLD.min_clean_auc_margin == -0.01
    assert H1_THRESHOLD.min_auprc_margin == 0.0
    assert H1_THRESHOLD.max_ece_margin == 0.0
    assert H2_THRESHOLD.max_asr_ratio == 0.80
    assert H2_THRESHOLD.min_delta_delta_auc == 0.05
    assert H2_THRESHOLD.min_clean_auc_margin == -0.01
    assert H3_THRESHOLD.max_adjusted_p == 0.05
    assert H3_THRESHOLD.min_clean_auc_margin == -0.01
    assert "<= 0.05" in H3_THRESHOLD.criterion


def _h1_evidence(**overrides: object) -> HypothesisEvidence:
    fields: dict[str, object] = {
        "p_value": 0.01,
        "clean_auc_margin": 0.02,
        "auprc_margin": 0.03,
        "ece_margin": -0.01,
    }
    fields.update(overrides)
    return HypothesisEvidence(**fields)


def test_h1_is_supported_only_with_margin_and_significance() -> None:
    supported = hypothesis_verdict(H1_THRESHOLD, _h1_evidence())
    assert supported.verdict is Verdict.SUPPORTED

    violated = hypothesis_verdict(H1_THRESHOLD, _h1_evidence(clean_auc_margin=-0.02))
    assert violated.verdict is Verdict.NOT_SUPPORTED

    undecided = hypothesis_verdict(H1_THRESHOLD, _h1_evidence(p_value=0.20))
    assert undecided.verdict is Verdict.INCONCLUSIVE


def test_h1_requires_auprc_and_ece_margins() -> None:
    worse_auprc = hypothesis_verdict(H1_THRESHOLD, _h1_evidence(auprc_margin=-0.01))
    assert worse_auprc.verdict is Verdict.NOT_SUPPORTED

    worse_ece = hypothesis_verdict(H1_THRESHOLD, _h1_evidence(ece_margin=0.02))
    assert worse_ece.verdict is Verdict.NOT_SUPPORTED

    missing = hypothesis_verdict(
        H1_THRESHOLD,
        HypothesisEvidence(p_value=0.01, clean_auc_margin=0.02),
    )
    assert missing.verdict is Verdict.INCONCLUSIVE
    assert any("auprc_margin" in reason for reason in missing.reasons)
    assert any("ece_margin" in reason for reason in missing.reasons)


def test_h3_uses_the_holm_adjusted_p_value() -> None:
    raw_only = hypothesis_verdict(
        H3_THRESHOLD,
        HypothesisEvidence(p_value=0.01, adjusted_p=0.20, clean_auc_margin=0.0),
    )
    assert raw_only.verdict is Verdict.INCONCLUSIVE

    corrected = hypothesis_verdict(
        H3_THRESHOLD,
        HypothesisEvidence(p_value=0.20, adjusted_p=0.01, clean_auc_margin=0.0),
    )
    assert corrected.verdict is Verdict.SUPPORTED


def test_h2_requires_delta_delta_auc_asr_ratio_and_clean_auc() -> None:
    supported = hypothesis_verdict(
        H2_THRESHOLD,
        HypothesisEvidence(
            p_value=0.01,
            delta_delta_auc=0.06,
            asr=0.10,
            asr_c0=0.20,
            clean_auc_margin=0.0,
        ),
    )
    assert supported.verdict is Verdict.SUPPORTED

    bad_asr = hypothesis_verdict(
        H2_THRESHOLD,
        HypothesisEvidence(
            p_value=0.01,
            delta_delta_auc=0.06,
            asr=0.18,
            asr_c0=0.20,
            clean_auc_margin=0.0,
        ),
    )
    assert bad_asr.verdict is Verdict.NOT_SUPPORTED

    degraded_clean = hypothesis_verdict(
        H2_THRESHOLD,
        HypothesisEvidence(
            p_value=0.01,
            delta_delta_auc=0.06,
            asr=0.10,
            asr_c0=0.20,
            clean_auc_margin=-0.02,
        ),
    )
    assert degraded_clean.verdict is Verdict.NOT_SUPPORTED

    missing_clean = hypothesis_verdict(
        H2_THRESHOLD,
        HypothesisEvidence(p_value=0.01, delta_delta_auc=0.06, asr=0.10, asr_c0=0.20),
    )
    assert missing_clean.verdict is Verdict.INCONCLUSIVE
    assert any("clean_auc_margin" in reason for reason in missing_clean.reasons)


def test_missing_evidence_is_inconclusive_not_a_failure() -> None:
    result = hypothesis_verdict(H3_THRESHOLD, HypothesisEvidence(p_value=0.01))

    assert result.verdict is Verdict.INCONCLUSIVE
    assert not math.isnan(result.p_value)
