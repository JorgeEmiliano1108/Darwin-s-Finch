# Represent bulges with aligned gaps

## Context

`ARCHITECTURE.md` allows `bulge_type ∈ {none, DNA, RNA}`, but the original
validator required `guide_seq` and `target_seq` to have identical lengths with
no gaps. That made DNA/RNA bulges unrepresentable: any real bulge (an insertion
or deletion between guide and target) would be rejected as a length mismatch.

## Decision

Bulges are represented with `-` in the aligned sequences.

- `guide_seq` and `target_seq` must have the same **aligned** length.
- `guide_seq` must have exactly 20 non-gap characters.
- A gap in `target_seq` is a **DNA bulge**.
- A gap in `guide_seq` is an **RNA bulge**.
- If there are gaps, `bulge_type` must be `DNA` or `RNA` and match the side of
  the gap. If there are no gaps, `bulge_type` must be `none`.
- `mismatches` counts only positions where both characters are in `ACGT` and
  differ. Gaps are not mismatches.
- The allowed alphabet is `ACGT-`; any other character is rejected.

## Consequences

- Real CIRCLE-Seq records with bulges can be ingested without lossy
  preprocessing.
- Downstream code (tokenization, attacks) must tolerate `-`. The mock tokenizer
  maps it; a real DNABERT-2 tokenizer may split or ignore it, which is recorded
  as a Phase 2 integration concern.
- The alignment is assumed to come from upstream. This project does not compute
  alignments.
- `bulge_type` is validated against the gap pattern, so a mislabeled record
  fails loudly instead of silently distorting the dataset.
