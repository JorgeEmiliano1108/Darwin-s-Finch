#!/usr/bin/env python3
"""Ingest a real CIRCLE-seq table into the project's canonical contract.

This script normalizes a source table (tsailab/circleseq identified_matched
output, e.g. GSE228569) into the REQUIRED_COLUMNS schema, validates it, and
writes a canonical Parquet plus a provenance manifest. It does not create
train/val/test splits because real CIRCLE-seq exports may be single-guide or
positives-only; use scripts/01_prepare_data.py once the dataset is split-ready.
"""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from darwin_ann.artifacts import sha256_file, write_once_json, write_once_parquet
from darwin_ann.data import guide_sequences, validate_circle_seq
from darwin_ann.sources import CircleSeqPipelineSource


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="identified_matched.txt(.gz)")
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Canonical Parquet path (write-once)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional provenance manifest JSON path (write-once)",
    )
    parser.add_argument(
        "--source-name",
        default="gse228569",
        help="Logical source label recorded in the manifest",
    )
    parser.add_argument(
        "--source-url",
        default="",
        help="Source URL/DOI/FTP recorded in the manifest",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source = CircleSeqPipelineSource()
    frame = source.read(args.input)
    frame = validate_circle_seq(frame)

    output = write_once_parquet(args.output, frame)
    manifest = {
        "schema_version": 1,
        "source_name": args.source_name,
        "source_url": args.source_url,
        "adapter": {
            "name": source.name,
            "version": source.version,
            "license_note": source.license,
        },
        "input": {
            "path": str(args.input),
            "sha256": sha256_file(args.input),
        },
        "output": {
            "path": str(output),
            "sha256": sha256_file(output),
        },
        "n_records": len(frame),
        "n_guides": int(frame["guide_id"].nunique()),
        "n_unique_guide_seqs": len(guide_sequences(frame)),
        "labels": {str(k): int(v) for k, v in frame["label"].value_counts().to_dict().items()},
        "bulge_types": {
            str(k): int(v) for k, v in frame["bulge_type"].value_counts().to_dict().items()
        },
        "columns": list(frame.columns),
        "split_ready": bool(frame["guide_id"].nunique() >= 2 and frame["label"].nunique() >= 2),
        "notes": [
            "CIRCLE-seq reports detected off-target sites (positives).",
            "Negatives/holdout guide split require a multi-guide labeled dataset.",
        ],
    }
    manifest_path = args.manifest
    if manifest_path is not None:
        write_once_json(manifest_path, manifest)
        manifest["manifest_path"] = str(manifest_path)
    print(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
