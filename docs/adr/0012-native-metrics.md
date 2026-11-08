# Native robustness metrics

## Status

Accepted (Phase 4).

## Context

`ARCHITECTURE.md` originally described `Metrics` as a thin adapter over the
vendored GenoArmory. The vendored source exposes attack/defense artifact
classes but no callable ASR, Adv AUC or Delta AUC routine. Building an adapter
would mean calling framework internals that do not exist, or vendoring a
different version without a pinned review.

The metrics needed here are small, fully specified and already have typed
inputs (`clean_logits`, `adv_logits`, `labels`) produced by the native attack
module and the C1 evaluator.

## Decision

- `Metrics` is native and pure; it does not import GenoArmory.
- `compute_clean_auc`, `compute_attack_metrics` and `compute_trivial_baseline`
  take tensors and return immutable results.
- ASR is restricted to examples that were clean-correct:
  `successful = clean_correct and adv_pred != label`, denominator
  `n_clean_correct`. No clean-correct examples leaves ASR undefined; the row is
  written as `valid=false` and never fabricates ASR from the full split.
- Every metrics record includes the trivial baselines (`majority_auc=0.5`,
  seeded `random_auc`, `majority_acc`) and a diagnostic gate:
  `threshold = max(0.55, random_auc + 0.05)`,
  `sanity_margin = clean_auc - threshold`, and
  `sanity_passed = n_clean_correct > 0 and sanity_margin >= 0`.
- `valid` describes **provenance integrity**: hashes, run status, generator
  agreement and at least one clean-correct example. A provenance failure writes
  `valid=false`, `status="Pendiente"` and no ASR/Delta AUC.
- A provenance-valid run whose clean AUC does not beat the majority baseline is
  still published with `sanity_passed=false`; the numbers are mathematically
  correct even when the mock model has not learned. Real acceptance requires
  `sanity_passed=true` before treating a run as evidence.
- JSON files remain the source of truth. MLflow stays out of the critical path
  until the JSON schema is stable.

## Consequences

- Metrics are reproducible from logits without any framework import.
- `genoarmory_source` in the environment manifest remains provenance for the
  vendored code, but no phase depends on it.
- Phase 4 can add tracking and later mirror the JSON into another tracker
  without changing the metric definitions.
