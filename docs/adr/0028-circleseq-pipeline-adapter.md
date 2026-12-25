# Adapter for raw CIRCLE-seq pipeline output (GSE228569)

## Status

Accepted (2026-12-24).

## Context

Users asked where to obtain an open-source CIRCLE-seq dataset. Two verified
public sources exist for CRISPR off-target CIRCLE-seq (not eccDNA "Circle-seq"):

- Tsai et al. (2017), `10.1038/nmeth.4278`, PMC5924695: Supplementary Table 2
  is already handled by `CircleSeqSupplementarySource`; the raw sequencing
  reads are in NCBI SRA `SRP103697` / BioProject `PRJNA382385`.
- GEO `GSE228569` (Mayuranathan et al., 2023, PMID 37400614): a small
  CIRCLE-seq export produced by `tsailabSJ/circleseq`, distributed as
  `GSM7124235_CIRCLEseq_175_identified_matched.txt.gz` inside
  `GSE228569_RAW.tar`. That table uses 16 columns (aligned protospacer + PAM,
  read counts, coordinates) rather than the project's `REQUIRED_COLUMNS`.

The existing adapters expect curated, already-normalized tables. Ingesting a
real pipeline export required a new source adapter without changing the data
contract or duplicating the validation rules in `darwin_ann.data`.

## Decision

1. `CircleSeqPipelineSource` + `normalize_circle_seq_pipeline` in
   `src/darwin_ann/sources.py` map `*_identified_matched.txt` output to exactly
   `REQUIRED_COLUMNS` and delegate to `validate_circle_seq`.
2. The adapter trims the 2-nt PAM from aligned 20+PAM sequences, prefers the
   gapped alignment columns when they carry DNA/RNA bulges, recomputes
   `mismatches` from sequences (ignoring gaps), emits deterministic
   `record_id`s, and collapses duplicate `(guide_seq, target_seq)` pairs to
   their first locus in deterministic order.
3. `scripts/15_ingest_circle_seq.py` is the thin orchestration seam: it writes
   one canonical Parquet plus a write-once provenance manifest (input/output
   SHA-256, counts, `split_ready`). It never invents splits, negatives or
   training results.
4. GSE228569 is a single-guide, positives-only source: it is used to validate
   real ingestion, not model generalization. The primary real dataset remains
   the multi-guide NAR 2020 benchmark documented in `docs/DATASET.md`.

## Consequences

- The real GSE228569 export normalizes to 670 unique pairs from 683 rows
  (`DNA` 146, `RNA` 60, `none` 464), with `split_ready=false`.
- Tests cover both a small synthetic pipeline table and the real GEO structure;
  the real-file test skips when the local download is absent so CI stays clean.
- No adapter may claim `source_assay='CIRCLE-Seq'` for eccDNA Circle-seq
  datasets, which measure a different biological phenomenon.
