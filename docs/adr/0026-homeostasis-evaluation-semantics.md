# Homeostasis uses frozen statistics at evaluation

## Status

Accepted (2026-12-22). Refines the C1 semantics of ADR-0018 and the
persistence rule of ADR-0024.

## Context

The C1.1 homeostasis hooks normalised every `LayerNorm` output with the mean
and variance of the *current batch*, in training and in evaluation. Two runs of
the same checkpoint therefore disagreed depending on how examples were
batched: with the weights of `EXP-C1.1-REAL-TRACE`, the clean test AUC was
0.5311 at batch 32, 0.5212 at batch 64, 0.5165 at batch 8 and 0.6170 with a
shuffled loader. The same weights without hooks are stable at 0.7995
(maximum logit difference 5e-6). The reported C1.1 metrics were an artifact of
evaluation order, not a property of the model.

## Decision

- In training mode the hook keeps its current behaviour: it normalises with
  the batch statistics, and it accumulates running statistics in buffers
  registered on the model (`_homeostasis_mean_{i}`, `_homeostasis_variance_{i}`,
  `_homeostasis_count_{i}`), merged with the parallel mean/variance formula.
  Running statistics are updated under `torch.no_grad()` and never enter the
  gradient graph.
- In evaluation mode the hook uses the frozen running statistics. A freshly
  built hook starts at the configured targets, so evaluation is always
  deterministic.
- The buffers are part of the model `state_dict`, so they travel with
  `pytorch_model.bin` and are covered by the weights hash. `load_c1` applies
  the hooks *before* loading the checkpoint so the buffers exist; a checkpoint
  written without them fails closed instead of silently evaluating with batch
  statistics.
- A regression test asserts that evaluation logits are invariant to batch
  composition (`atol=1e-5`) and that running statistics change only in
  training mode.

## Consequences

- C1.1 evaluation is reproducible and independent of batch size and order.
  The rebuilt `EXP-C1.1-REAL-TRACE-V2` reports clean AUC 0.6424 in both its
  `metrics.json` and `metrics_report` (they disagreed before: 0.5311 vs
  0.5212), with FGSM Delta AUC 0.1223. It passes the pre-registered sanity
  gate (threshold 0.55), but it is below C0 (0.8189) and its Delta AUC is
  worse than C0's 0.0386, so it does not support H1 or H2.
- `EXP-C1.1-REAL-TRACE` is superseded by `EXP-C1.1-REAL-TRACE-V2`. The old
  artifact cannot be loaded by the new code (missing buffers); it is kept as
  historical evidence and must not be cited.
- The fix does not rescue the mechanism as a robustness claim: every
  alternative statistics axis measured (per example, per position, per
  hidden unit) also collapses the clean AUC (0.386-0.491) compared with the
  same weights without hooks (0.7995). DP3 homeostasis remains a documented
  negative result at inference on this model.
- C1.2 (selective TTA/OOD) on V2 leaves Delta AUC unchanged (0.1222) and
  C1.3 (ensemble C0+C1.0+V2) reaches clean AUC 0.7248 with Delta AUC 0.0550.
  None of the C1 variants beats C0 on clean AUC or Delta AUC, so H1/H2 stay
  unsupported at tracer scale and `N/E` for the definitive matrix.
