# Multi-assay provenance and target quarantine for the NAR benchmark

## Status

Accepted (2026-12-19).

## Context

The NAR 2020 benchmark (Yan et al., `10.1093/nar/gkaa930`, CC BY 4.0) was
ingested to widen the real data beyond the 11 unique guide sequences of Tsai
et al. Its Supplementary Table 6 has 88,986 rows over 16 unique guides, but it
merges off-target sites detected by CIRCLE-seq, Digenome-seq, SITE-Seq,
GUIDE-seq, HTGTS and other assays. The data contract only accepted
`source_assay='CIRCLE-Seq'`, so labelling the benchmark as CIRCLE-Seq would
have been false provenance.

Two further facts appeared while projecting the split:

- Grouping by guide sequence leaves near-duplicate target sequences on both
  sides of a partition (78 pairs at identity 0.9, 21 exact pairs).
- With 16 groups and `min_holdout_groups=2`, K=5 cannot place two groups in
  every fold validation; K=4 does.

## Decision

1. `source_assay` is declared provenance: any non-empty assay label is
   accepted. `CIRCLE-Seq` remains the value of the Tsai adapter.
2. The NAR benchmark is ingested as `Yan2020-benchmark`; Tsai stays as
   cross-validation, not as the primary source.
3. Duplicate `(guide_seq, target_seq)` pairs collapse deterministically: a
   pair is positive if any cell line detected it, `guide_id` keeps every
   contributing cell line, and the first coordinate in sorted order is kept.
4. Before splitting, targets involved in cross-guide near-duplicate pairs at
   identity 0.9 are quarantined. The raw source is untouched and the
   quarantine manifest records every removed target.
5. The primary protocol is the 80/10/10 grouped holdout. K=5 is recorded as
   infeasible for this source; K=4 is the largest feasible secondary split.

## Consequences

- The real primary split is 12/2/2 groups (train/val/test), with both classes
  in every partition and no cross-guide target conflict at 0.9.
- `Yan2020-benchmark` negatives are benchmark negatives, not experimentally
  proven non-cleavable sites; the dataset card keeps that distinction.
- The benchmark is strongly imbalanced (188 positives over 67,687 records
  after quarantine), so training must not treat accuracy as the target metric.
- Any future source declares its own assay label; no adapter may reuse
  `CIRCLE-Seq` for data it did not measure.
