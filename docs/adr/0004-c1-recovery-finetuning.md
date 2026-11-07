# Optional C1 recovery fine-tuning

## Status

Accepted (Phase 3).

## Context

Aggressive pruning can damage clean accuracy. C1 may need a short recovery
fine-tune, but it must not leak validation/test data and must remain
provenance-complete.

## Decision

- Recovery is optional; `plasticity.recovery_epochs=0` skips it.
- When enabled, C1 is fine-tuned on `train`, early-stopped on `val`, and
  evaluated on `test`. The test split is never used for optimization.
- The existing supervised training module is reused; masks remain part of the
  model forward, so recovery cannot restore pruned synapses.
- Weights are written under `models/c1/{exp_id}` and the run manifest under
  `results/runs/{exp_id}`. Mask hashes and plasticity hyperparameters are
  recorded in `models/c1/{exp_id}/plasticity.json`.

## Consequences

- C1 recovery uses the same deterministic seed and artifact rules as C0.
- A C1 run with recovery has `training_history.json`; a run without recovery
  has only the C1 manifest and checkpoints.
- C1 evaluation reuses the adversarial examples generated for C0; it never
  regenerates attacks against C1.
