# Guide-disjoint stratified splits with tolerance

## Status

Superseded by ADR-0017 (grouped splits by homology and chromosome) and ADR-0021
(split integrity) on 2026-12-19. The tolerance described below is no longer the
contract: ADR-0021 forbids widening it silently. This document is kept for
historical context only.

## Context

`ARCHITECTURE.md` promises 80/10/10 splits by record, stratified by `label`, with
disjoint `guide_id`. The original implementation used `GroupShuffleSplit` on
guides, which:

- produced 75/8.3/16.7 on a 12-guide fixture;
- left `val` with a single guide;
- did not stratify by label;
- derived undocumented seeds (`seed + 1`, `seed + offset`);
- wrote split artifacts on every call, including evaluation.

## Decision

Splits are produced by `prepare_splits(df, cfg)`, which is pure with respect to
the DataFrame and writes artifacts exactly once.

- Target ratios are 80/10/10 **by record**.
- Guides are assigned whole; no guide appears in two splits.
- Assignment is deterministic given `cfg.seed`: guides are shuffled with a
  seeded RNG and packed greedily into the split that best reduces the deviation
  from the per-split record and positive-label targets.
- Tolerance is `±3 pp`, widened to `±1.5 × (largest guide share)` when guide
  granularity makes ±3 pp impossible. This keeps small fixtures honest without
  pretending a 12-guide dataset can hit 80/10/10 exactly.
- Each split must contain both classes; otherwise the split fails loudly.
- `build_dataloaders(splits, tokenizer, cfg)` no longer computes or writes
  splits. `load_splits(cfg)` reads them back and verifies the manifest hashes.
- The manifest records the seed, ratios, tolerance, per-split hashes, counts and
  positive rate.

## Consequences

- Evaluation can never silently overwrite the training split.
- A bad split is an error, not an experiment with misleading metrics.
- Tiny datasets may need more guides to pass; tests use enough guides to make
  the contract meaningful.
- The original `ARCHITECTURE.md` signature changed; see the updated §2.1.
