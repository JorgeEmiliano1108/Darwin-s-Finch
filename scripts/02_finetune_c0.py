#!/usr/bin/env python3
"""Fine-tune C0 and write its provenance under ``results/runs/{exp_id}``."""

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

from darwin_ann.config import load_config
from darwin_ann.data import build_dataloaders, load_splits
from darwin_ann.model import build_c0, finetune_c0
from darwin_ann.provenance import build_data_provenance
from darwin_ann.reproducibility import set_global_seed
from darwin_ann.runs import run_dir
from darwin_ann.tokenization import build_tokenizer, token_space_for


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="YAML experiment config")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Remove the existing run directory and weights before retrying",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app = load_config(args.config)
    set_global_seed(app.seed)

    splits = load_splits(app.data)
    tokenizer = build_tokenizer(app.model)
    token_space = token_space_for(
        tokenizer,
        model_id=app.model.model_id,
        revision=app.model.revision,
    )
    loaders = build_dataloaders(splits, tokenizer, app.data)
    model = build_c0(app.model)

    training = replace(app.training, overwrite=args.force) if args.force else app.training
    directory = finetune_c0(
        model,
        loaders["train"],
        loaders["val"],
        training,
        app_config=app,
        test_loader=loaders["test"],
        data_info=build_data_provenance(app.data),
        token_space=token_space,
    )

    metrics_path = directory / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "run_dir": str(run_dir(app.training)),
                "weights_dir": str(Path(app.training.weights_dir) / app.training.exp_id),
                "metrics": metrics,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
