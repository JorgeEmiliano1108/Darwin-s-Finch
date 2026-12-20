#!/usr/bin/env python3
"""Compute native robustness metrics from a run and its C0 attack manifest."""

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

from darwin_ann.metrics_report import (
    build_adapted_metrics_records,
    build_ensemble_metrics_records,
    build_metrics_records,
    write_metrics_records,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        required=True,
        type=Path,
        action="append",
        help="Path to results/runs/{exp_id}/run_manifest.json (repeat for ensembles)",
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="Combine the --run members into one ensemble evaluation (requires >= 2 runs)",
    )
    parser.add_argument(
        "--adapt",
        action="store_true",
        help="Evaluate a single run with selective TTA/OOD (C1.2), not --ensemble",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=None,
        help="Also adapt rows whose confidence falls below this threshold (with --adapt)",
    )
    parser.add_argument(
        "--ood-quantile",
        type=float,
        default=0.95,
        help="Validation quantile for the Mahalanobis threshold (default: 0.95, with --adapt)",
    )
    parser.add_argument(
        "--attacks",
        required=True,
        type=Path,
        help="Path to results/adversarial/attack_runs/{exp_id}.json",
    )
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=Path("results/metrics"),
        help="Output directory (default: results/metrics)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.ensemble and args.adapt:
        raise ValueError("--ensemble y --adapt no son combinables")
    if args.ensemble:
        records = build_ensemble_metrics_records(args.run, args.attacks)
    elif args.adapt:
        if len(args.run) != 1:
            raise ValueError("--adapt requiere exactamente un --run")
        records = build_adapted_metrics_records(
            args.run[0],
            args.attacks,
            confidence_threshold=args.confidence_threshold,
            quantile=args.ood_quantile,
        )
    elif len(args.run) == 1:
        records = build_metrics_records(args.run[0], args.attacks)
    else:
        raise ValueError("Pasa --ensemble para combinar varios --run o usa un solo --run")
    paths = write_metrics_records(records, args.metrics_dir)
    print(
        json.dumps(
            {
                "metrics_dir": str(args.metrics_dir),
                "files": [str(path) for path in paths],
                "records": records,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
