# Attack coverage and imbalance transparency for real runs

## Status

Accepted (2026-12-20).

## Context

The real tracer bullet (`EXP-REAL-TRACE`, T-705) exposed two reading hazards
that the metrics record did not make visible:

- DNABERT-2 is a BPE tokenizer. Per ADR-0010 only single-base tokens are
  eligible for substitution, because replacing a multi-base token would change
  the aligned length and break the L0 budget. In the real test split
  (6,710 examples, 9–13 attended tokens each) only 4,080 examples admit any
  substitution and at most one token per example, so every epsilon from 0.01
  to 0.5 produced the identical adversarial tensor.
- The real split has 188 positives over 67,687 records (test prevalence
  0.358 %). C0 predicted no positives in test, so `accuracy` equalled the
  majority rate and the ASR denominator (clean-correct examples) consisted
  almost entirely of true negatives.

A reader of the tracking table alone could not see either fact.

## Decision

1. The token space stays single-base only (ADR-0010). No multi-base
   substitution is introduced to manufacture a larger attack.
2. Every attack metrics record reports `attack_coverage`: examples changed,
   tokens changed and the changed fraction. An attack that touches few
   examples is reported as low coverage, never as robustness.
3. Every metrics record reports `n_positive` and the clean-correct breakdown
   by class (`n_clean_correct_positive` / `n_clean_correct_negative`), plus
   `clean_auprc` and `adv_auprc`. AUPRC is the ranking metric read under this
   imbalance (a constant predictor scores at the positive rate); the
   pre-registered clean-AUC sanity gate is unchanged and no threshold is
   tuned on test.
4. C1 homeostasis (C1.1) is persisted in `plasticity.json`
   (`homeostasis`, coefficient and targets) and reapplied by `load_c1`;
   hooks are not in the state dict, so without this a reloaded C1.1 silently
   behaved as C1.0. Legacy sidecars without the fields load as
   `homeostasis=False`.
5. TTA/OOD evaluation wiring (C1.2) and ensemble evaluation wiring (C1.3)
   are not part of the metrics pipeline yet. Until they are, C1.2/C1.3 stay
   `N/E`; this ADR does not claim them.

   *Addendum (2026-12-20).* Ensemble evaluation (C1.3) is now wired:
   `evaluate_ensemble_on_c0_attacks` combines member logits only when every
   member evaluated identical cached examples, and
   `build_ensemble_metrics_records` invalidates the whole ensemble if any
   member fails provenance. C1.2 remains `N/E`: it needs a feature-extraction
   seam in `model.py` (mock pooled features and the HF pooler) plus a
   detector fitted on validation features, which is the next slice.

   *Addendum 2 (2026-12-20).* C1.2 is now wired the same way:
   `extract_features` exposes pooled features through two adapters (the
   mock's `pooled_features` and the HF base model, whose remote code returns
   plain tuples on DNABERT-2), `selective_tta_batch` adapts one bounded
   temperature per flagged row, and `build_adapted_metrics_records` fits the
   detector on validation features from the run manifest. Measured on the
   collapsed C1.1 it changes nothing (delta AUC identical), which is the
   honest result for that base model.

## Consequences

- T-705 numbers must be read with coverage 4,080/6,710: Delta AUC 0.0386 and
  ASR 0.0 describe a one-token attack on 61 % of the split, not a robustness
  result. H1–H3 remain `N/E`.
- Epsilon sweeps on this token space only become distinct experiments when
  they change the L0 budget over eligible tokens; reporting coverage makes
  collapsed sweeps obvious instead of duplicating rows.
- Writing metrics with the new fields collides (write-once) with records
  written before this ADR; regenerate into a fresh metrics directory and
  keep the old one under `results/legacy/` (git-ignored).
