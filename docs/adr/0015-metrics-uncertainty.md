# Metrics uncertainty

## Status

Accepted (Phase 4 hardening).

## Context

The metrics report published point estimates of ASR and Delta AUC. With a
small test split, two runs can differ by several points purely by sampling
noise, and the tracking table gave no signal about that uncertainty. The
project already has a single seed per experiment and forbids unsown
randomness, so any interval must be reproducible without adding a dependency.
`scipy` was removed in ADR-0013 and must not come back for this.

## Decision

- Add `bootstrap_attack_intervals` to `metrics.py`. It is pure and takes the
  same paired logits as `compute_attack_metrics`.
- Use a percentile bootstrap with 1000 resamples and 95% confidence by
  default. Both values are module constants, not per-run config, so the JSON
  schema stays stable.
- Resample with `numpy.random.default_rng(manifest["seed"])`. The same run and
  seed always produce the same interval.
- Bootstrap ASR over the clean-correct examples only, matching its
  denominator. If there are no clean-correct examples, the interval is
  `None`; the row is already invalid and never publishes ASR.
- Bootstrap Delta AUC over paired examples and skip resamples that contain a
  single class, because ROC-AUC is undefined there. If no resample is valid,
  the interval is `None`.
- Store the result in the metrics record as a single `uncertainty` object:

  ```json
  {
    "method": "percentile_bootstrap",
    "resamples": 1000,
    "confidence": 0.95,
    "asr": [0.18, 0.34],
    "delta_auc": [0.21, 0.48]
  }
  ```

  Clean and invalid rows set `uncertainty` to `null`.
- Uncertainty describes sampling noise only. It does not change `valid`,
  `sanity_passed` or `status`; provenance remains the validity gate
  (ADR-0012).

## Consequences

- A reader can tell whether two ASR values are distinguishable before claiming
  an improvement.
- The interval is deterministic and needs no new dependency.
- Report generation cost grows with `resamples × n`. On the project test sizes
  this is seconds per attack row; a much larger corpus would need a dedicated
  performance slice, not a schema change.
- The tracking table keeps its columns; uncertainty is available in the JSON
  source of truth and can be surfaced in a later presentation change.
