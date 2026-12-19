# Derived negatives for a positives-only CIRCLE-Seq source

## Status

Accepted (2026-12-18).

## Context

CIRCLE-Seq reports the sites that were cleaved. The public table therefore
contains only positives (`label=1`): 5549 unique sites from 19 guides. A binary
classifier and every AUC-based hypothesis need a `label=0` class, and the
project contract requires both classes per split.

Real non-cleaved loci cannot be sampled without a reference genome and an
annotation track, which are not part of this repository. Treating
"not detected" as "non-cleavable" would be an unfounded biological claim.

## Decision

- The negative class is **derived**, generated before training and never inside
  the training loop, with a registered seed.
- Default policy `cross_guide`: for guide A, take an off-target target sequence
  from another guide B, mutate at least two bases, and keep B's real
  coordinates. Ratio 1:1 by default.
- Alternative `shuffle`: permute the bases of a positive and keep its
  coordinates. Used as a sensitivity check, not as the main analysis.
- Every negative keeps `label=0` and the recipient `guide_id`; `mismatches` is
  recomputed and `bulge_type` is derived from the gap side.
- Duplicate pairs and collisions with positives are dropped so the frame passes
  `validate_circle_seq`.

## Alternatives considered

- **Random genomic sites as negatives.** Scientifically preferable; blocked
  until a reference genome is available.
- **Undetected sites as true negatives.** Unknown: absence of detection is not
  absence of cleavage.
- **Downsampling or one-class evaluation.** Loses AUC/PR comparability with the
  literature.
- **Pure shuffles only.** No donor locus, but destroys any realistic sequence
  structure.

## Consequences

- The dataset is balanced (5549 positives + 5549 negatives) and splittable.
- `label=0` means "derived negative", not "experimentally non-cleavable". Every
  table must carry that caveat.
- Donor coordinates are real, but the sequence is a mutated derivative of the
  donor site; a donor target could still appear as a positive for another guide
  in a different split. Guide-disjoint splits mitigate this but do not remove
  it.
- Effective sample size is **guide-level** (19 guides, 11 homology groups, one
  group with 36 % of the records), not the 11k rows. Statistical power must be
  argued at the guide level.
- When a reference genome is available, real genomic negatives replace the
  derived ones and the policy is re-evaluated.
