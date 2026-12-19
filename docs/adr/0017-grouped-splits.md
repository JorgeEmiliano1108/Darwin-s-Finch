# Grouped splits by homology and chromosome

## Status

Accepted (2026-12-18).

## Context

ADR-0008 assigned whole guides to splits, stratified by label. That prevents
record-level leakage from the same guide, but two leaks remain:

- Two different guides can be near-identical sequences (homology), so a model
  can memorize one and score the other.
- Records from the same chromosome can land in both train and test, which
  measures interpolation inside a chromosome instead of generalization.

The thesis protocol requires an anti-leakage split by homology and chromosome.

## Decision

- Guides are nodes of a union-find. Two guides are unioned when they share a
  chromosome or when their ungapped Hamming identity is at least
  `homology_identity` (configurable, `None` keeps the legacy behaviour).
- Whole groups are assigned to `train`/`val`/`test`; a group never crosses
  splits, so a homology cluster and a chromosome are indivisible.
- `holdout_chromosomes` forces every group containing those chromosomes into
  `test`. Because a chromosome belongs to exactly one group, chromosome sets of
  the three splits are disjoint by construction.
- `manifest.json` records `grouping` (mode, threshold, holdout, number of
  groups). The split contract re-checks chromosome disjointness and holdout
  placement.
- Class coverage recovery moves whole groups, never individual guides.

## Alternatives considered

- **k-mer Jaccard similarity.** Faster for large G, but approximate and
  sensitive to k; Hamming over 20 nt guides is exact and cheap at this scale.
- **MMseqs/CD-HIT clustering.** The right tool for genome-scale extracts, but
  an external dependency not justified for the thesis extract.
- **Chromosome-only stratification.** Removes the chromosome leak but keeps
  homologous guides across splits.

## Consequences

- The pairwise homology scan is O(G^2); a pigeonhole prefilter is the next step
  if the guide count grows.
- Large groups widen the tolerance (`1.5 × largest group share`), which is
  already the contract for guides.
- The default path is unchanged, so existing configurations and tests keep
  their behaviour.

## Revision (2026-12-18)

Real CIRCLE-Seq guides have off-target sites on many chromosomes, so unioning
by chromosome unconditionally collapses every guide into a single group.
Chromosome union now applies only when `holdout_chromosomes` is non-empty. A
homology-only split keeps whole guides and lets chromosomes cross splits; that
trade-off is declared instead of hidden. Guide-disjoint splitting (ADR-0008)
is preserved in both modes.
