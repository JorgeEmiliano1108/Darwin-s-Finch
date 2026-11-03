#!/usr/bin/env python3
"""Prepare CIRCLE-Seq data: ingest, validate, split and write artifacts.

This script only orchestrates. All domain logic lives in ``darwin_ann.data``.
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

from darwin_ann.artifacts import write_once_parquet
from darwin_ann.config import load_config
from darwin_ann.data import generate_synthetic_circle_seq, load_circle_seq, prepare_splits
from darwin_ann.reproducibility import set_global_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="YAML experiment config")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app = load_config(args.config)
    set_global_seed(app.seed)

    if app.data.synthetic:
        synthetic = generate_synthetic_circle_seq(app.data)
        raw_path = Path(app.data.raw_dir) / "synthetic_circle_seq.parquet"
        write_once_parquet(raw_path, synthetic)
        print(f"Datos sintéticos escritos en {raw_path} ({len(synthetic)} registros)")

    frame = load_circle_seq(app.data)
    splits = prepare_splits(frame, app.data)

    summary = {
        "processed_path": str(app.data.processed_path),
        "splits_dir": str(app.data.splits_dir),
        "splits": {
            name: {
                "n_records": len(split),
                "n_guides": int(split["guide_id"].nunique()),
                "positive_rate": float(split["label"].mean()),
            }
            for name, split in splits.items()
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
