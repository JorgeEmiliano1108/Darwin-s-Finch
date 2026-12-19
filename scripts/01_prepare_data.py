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

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from darwin_ann.artifacts import write_once_json, write_once_parquet
from darwin_ann.config import AppConfig, load_config
from darwin_ann.data import (
    generate_synthetic_circle_seq,
    guide_sequences,
    load_circle_seq,
    plan_folds,
    plan_splits,
    prepare_folds,
    prepare_splits,
    split_group_counts,
)
from darwin_ann.reproducibility import set_global_seed
from darwin_ann.sources import NegativePolicy, build_labeled_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="YAML experiment config")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate the split/fold plan without writing split or fold artifacts",
    )
    return parser


def _split_summary(split: pd.DataFrame, n_groups: int) -> dict[str, object]:
    return {
        "n_records": len(split),
        "n_guides": int(split["guide_id"].nunique()),
        "n_unique_guide_seqs": len(guide_sequences(split)),
        "n_groups": n_groups,
        "positive_rate": float(split["label"].mean()),
    }


def _report_plan(frame: pd.DataFrame, app: AppConfig, policy: NegativePolicy | None) -> int:
    """Print the feasibility of the holdout and fold plans without writing them."""

    derive = None if policy is None else lambda part: build_labeled_dataset(part, policy)
    report: dict[str, object] = {}
    feasible = True

    try:
        plan = plan_splits(frame, app.data, negatives=derive)
    except Exception as exc:  # any contract failure is the report, not a crash
        report["holdout"] = {"feasible": False, "error": str(exc)}
        feasible = False
    else:
        counts = split_group_counts(frame, plan.splits, app.data)
        report["holdout"] = {
            "feasible": True,
            "grouping": plan.grouping,
            "splits": {
                name: _split_summary(split, counts[name]) for name, split in plan.splits.items()
            },
        }

    if app.data.folds > 1:
        try:
            fold_plan = plan_folds(frame, app.data, negatives=derive)
        except Exception as exc:
            report["folds"] = {"feasible": False, "error": str(exc)}
            feasible = False
        else:
            folds: dict[str, object] = {}
            for index, fold in sorted(fold_plan.folds.items()):
                counts = split_group_counts(
                    pd.concat(fold.values(), ignore_index=True), fold, app.data
                )
                folds[str(index)] = {
                    name: _split_summary(split, counts[name]) for name, split in fold.items()
                }
            report["folds"] = {"feasible": True, "k": fold_plan.k, "folds": folds}

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if feasible else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app = load_config(args.config)
    set_global_seed(app.seed)

    if app.data.synthetic:
        synthetic = generate_synthetic_circle_seq(app.data)
        raw_path = Path(app.data.raw_dir) / "synthetic_circle_seq.parquet"
        write_once_parquet(raw_path, synthetic)
        print(
            f"Datos sintéticos escritos en {raw_path} ({len(synthetic)} registros)",
            file=sys.stderr,
        )

    frame = load_circle_seq(app.data)
    policy = None
    if app.negatives is not None and app.negatives.enabled:
        policy = NegativePolicy(
            strategy=app.negatives.strategy,
            ratio=app.negatives.ratio,
            seed=app.seed if app.negatives.seed is None else app.negatives.seed,
            mutations=app.negatives.mutations,
        )
    if args.check:
        return _report_plan(frame, app, policy)
    splits = prepare_splits(
        frame,
        app.data,
        negatives=None if policy is None else lambda part: build_labeled_dataset(part, policy),
    )
    negatives_info = None
    if policy is not None:
        negatives_info = {
            "strategy": policy.strategy,
            "ratio": policy.ratio,
            "seed": policy.seed,
            "mutations": policy.mutations,
            "n_positives": sum(int((split["label"] == 1).sum()) for split in splits.values()),
            "n_negatives": sum(int((split["label"] == 0).sum()) for split in splits.values()),
            "derivation": "por partición, tras asignar guías: sin donantes cruzados",
            "label_semantics": (
                "label=0 es un negativo derivado, no un sitio no cortable demostrado"
            ),
        }
        policy_path = Path(app.data.splits_dir) / "negatives_policy.json"
        policy_path.parent.mkdir(parents=True, exist_ok=True)
        write_once_json(policy_path, negatives_info)
    folds = (
        prepare_folds(
            frame,
            app.data,
            negatives=(
                None if policy is None else lambda part: build_labeled_dataset(part, policy)
            ),
        )
        if app.data.folds > 1
        else {}
    )

    summary = {
        "processed_path": str(app.data.processed_path),
        "splits_dir": str(app.data.splits_dir),
        "n_unique_guides": len(guide_sequences(frame)),
        "negatives": negatives_info,
        "splits": {
            name: {
                "n_records": len(split),
                "n_guides": int(split["guide_id"].nunique()),
                "n_unique_guides": len(guide_sequences(split)),
                "positive_rate": float(split["label"].mean()),
            }
            for name, split in splits.items()
        },
        "folds": {
            str(index): {name: len(split) for name, split in fold.items()}
            for index, fold in sorted(folds.items())
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
