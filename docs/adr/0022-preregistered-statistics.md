# Pre-registered statistics: grouped uncertainty, fold-level aggregation and H1-H3

## Status

Accepted (2026-12-19).

## Context

The evaluation protocol has three correlated levels: records inside a guide
sequence, seeds inside a fold, and folds inside a condition. Earlier code
resampled records for the bootstrap and pooled every trial when aggregating,
which treats correlated observations as independent and understates the
uncertainty. The prose criteria of H1-H3 and their executable thresholds had
also drifted: H2 promised "sin degradar el AUC limpio" without enforcing a
clean-AUC margin, and H3 wrote `< 0.05` while the code applied `<= 0.05`.

## Decision

1. **Grouped bootstrap.** `bootstrap_attack_intervals` accepts `groups`, one
   identifier per example (unique guide sequence or fold). Whole groups are
   resampled with replacement; ASR keeps its clean-correct denominator inside
   each resample. The result records `unit` (`record`/`group`) and `n_groups`.
2. **Honest ASR.** With no clean-correct example, ASR is `None`, never `0.0`.
   The attack row is not valid and the thesis reports it as non-conclusive.
3. **Fold-level aggregation.** `aggregate_records` reduces each fold to one
   mean and computes the reported mean, SD and bootstrap interval over fold
   means. A single fold yields a degenerate interval because no between-fold
   variability can be estimated.
4. **H1-H3.** Every number in a criterion string must exist as an enforced
   field. H2 requires a clean-AUC margin of `-0.01`; H3 uses the Holm-adjusted
   `p <= 0.05` and a clean-AUC margin of `-0.01`.
5. **K=5 is secondary.** The primary protocol stays the grouped 80/10/10
   holdout; folds are a robustness analysis, not the acceptance criterion.

## Consequences

- Confidence intervals are wider and honest: the effective sample size is the
  number of guide groups or folds, not the number of records.
- A test asserts the criterion text and the threshold fields stay congruent, so
  editing one without the other fails CI.
- `metrics_report` still bootstraps at record level until the attack cache
  carries record identifiers; that wiring is tracked as remaining work and the
  output says `unit: record` rather than pretending otherwise.
- ADR-0021's closing note that K-fold is the viable primary protocol is
  superseded by ADR-0021's own grouping contract plus the 2026-12-19 decision:
  80/10/10 is primary once the source has enough groups; K=5 is secondary.
