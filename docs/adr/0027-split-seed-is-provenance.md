# The split seed is artifact provenance, not the trial seed

## Status

Proposed (2026-12-22). Refines the seed rule of ADR-0007 for the data section.

## Context

The matrix pre-registers 10 repetitions per condition
(`configs/matrix_real.yaml`, seeds 42-51). Each trial config carries its seed
at the top level and `load_config` injects it into every section, so
`data.seed` equals the trial seed (ADR-0007). `load_splits` compared
`manifest.seed` with `cfg.seed` and rejected any mismatch.

The split artifacts are generated once: `data/splits/protocol-80-10-10` and
its `folds/fold_0` both record `seed: 42`. With a trial seed of 43 the loader
raised `Los splits se generaron con seed=42 y la config usa seed=43`, so 9 of
the 10 pre-registered seeds could not even load the primary split. Regenerate
the split per trial seed is not an option: every trial would see a different
train/val/test partition and the comparison across seeds would stop being
paired.

## Decision

- `DataConfig` gains an optional `split_seed`. When it is set, `load_splits`
  checks the manifest against it; when it is `None`, the check keeps using
  `data.seed` (current behaviour).
- `trial_config_payload` records `data.split_seed` from the base config's
  `data.seed` (or its existing `split_seed`) whenever it writes a trial seed,
  so every step of a trial (train, attack, C1) validates the same split
  artifacts.
- The trial seed keeps governing model initialisation, dropout and shuffling;
  the split seed only identifies the data artifacts.

## Consequences

- The 10 pre-registered seeds load the same fold artifacts; verified with the
  real fold 0 (54317/6848/6710 rows for seeds 42, 43 and 51).
- A config that points at splits generated with another seed still fails
  closed unless it declares that seed explicitly.
- The one-seed rule of ADR-0007 stays intact for every other section; this is
  a narrow, documented exception for data provenance.
