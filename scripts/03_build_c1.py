#!/usr/bin/env python3
"""Build C1 from a fine-tuned C0 and write masks, weights and provenance."""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from darwin_ann.artifacts import sha256_file
from darwin_ann.c1 import build_c1_experiment
from darwin_ann.config import AppConfig, load_config
from darwin_ann.data import build_dataloaders, load_splits
from darwin_ann.model import load_c0
from darwin_ann.reproducibility import set_global_seed
from darwin_ann.runs import sha256_path
from darwin_ann.tokenization import build_tokenizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="YAML C1 config")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Remove the existing run directory and weights before retrying",
    )
    return parser


def _data_provenance(app: AppConfig) -> dict[str, object]:
    splits_dir = Path(app.data.splits_dir)
    manifest = splits_dir / "manifest.json"
    return {
        "processed_path": str(app.data.processed_path),
        "processed_sha256": sha256_path(app.data.processed_path),
        "splits_dir": str(splits_dir),
        "splits_manifest_sha256": sha256_file(manifest) if manifest.exists() else None,
        "split_sha256": {
            name: sha256_path(splits_dir / f"{name}.parquet") for name in ("train", "val", "test")
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app = load_config(args.config)
    if app.plasticity is None or app.plasticity.source_exp_id is None:
        raise ValueError(f"La configuración {args.config} no declara plasticity.source_exp_id")

    set_global_seed(app.seed)

    source_weights = app.plasticity.source_weights_dir / app.plasticity.source_exp_id
    source_hash = sha256_path(source_weights)
    if source_hash is None:
        raise FileNotFoundError(f"No existe el checkpoint de C0: {source_weights}")

    model = load_c0(app.model, source_weights)
    tokenizer = build_tokenizer(app.model)
    splits = load_splits(app.data)
    loaders = build_dataloaders(splits, tokenizer, app.data)

    training = replace(app.training, overwrite=args.force) if args.force else app.training
    result = build_c1_experiment(
        model,
        loaders["train"],
        loaders["val"],
        loaders["test"],
        training,
        app.plasticity,
        app_config=app,
        data_info=_data_provenance(app),
        source_weights_sha256=source_hash,
    )

    print(
        json.dumps(
            {
                "run_dir": str(result.run_directory),
                "weights_dir": str(result.weights_directory),
                "metrics": result.metrics,
                "plasticity": result.plasticity,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
