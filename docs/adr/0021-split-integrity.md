# Split integrity: granularity tolerance, target-level leaks and per-split negatives

## Status

Accepted (2026-12-19).

## Context

Auditing the real Tsai extract exposed three ways a split could look valid while
being scientifically empty:

- The tolerance was widened silently to `1.5 * largest_share` (0.538), so a
  14 % test split passed an 80/10/10 contract.
- `_restore_class_coverage` moved whole groups after the greedy assignment and
  nothing recorded the move.
- Derived `cross_guide` negatives were generated *before* splitting, so a
  negative in train could be a two-base mutation of a positive in test. The
  guide-disjoint check did not see it because the guide differed.

Additionally, `guide_id` counts were reported as if they were independent
units, but the real extract has 19 `guide_id` over only 11 unique guide
sequences (cell-line replicates).

## Decision

1. The ratio tolerance is `max(split_tolerance, largest_share)`: groups are
   indivisible, so one group is the tightest always-feasible bound. The mode
   (`strict` / `granularity` / `relaxed`) is recorded in the manifest.
2. A group holding half the records or more rejects the holdout split unless
   `relaxed_split_tolerance` is set explicitly. The old implicit widening is
   gone.
3. `_restore_class_coverage` moves the smallest suitable group and every move
   is recorded in the manifest as `class_coverage_moves`.
4. `detect_split_leaks` checks near-duplicate target sequences across splits
   (`target_identity`, default 0.9), prefiltered by shared 8-mers.
5. When a negative policy is configured, `prepare_splits` applies it to each
   split after the guide assignment, so donors can never cross partitions.
6. The manifest reports `n_guides` and `n_unique_guide_seqs` separately.

## Consequences

- The current real protocol (80/10/10 over 11 groups) leaves one guide in
  test; `cross_guide` negatives cannot be derived there. Grouped K-fold on the
  development split is the viable primary protocol and the thesis must say so.
- Regenerating real splits requires deleting the write-once artifacts and a
  configuration that can actually satisfy the contract; no invalid manifest is
  fabricated to fill the gap.
- The target scan is linear in targets thanks to k-mer bucketing, not O(N^2).
