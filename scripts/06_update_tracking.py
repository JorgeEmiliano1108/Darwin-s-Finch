#!/usr/bin/env python3
"""Regenerate the tracking table between the TRACKING markers."""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from darwin_ann.tracking import TrackingOutOfDateError, update_tracking_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=Path("results/metrics"),
        help="Directory with metrics JSON files (default: results/metrics)",
    )
    parser.add_argument(
        "--doc",
        type=Path,
        default=_PROJECT_ROOT / "ARCHITECTURE.md",
        help="Document with the tracking markers (default: ARCHITECTURE.md)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if the table is out of date instead of rewriting it",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        changed = update_tracking_file(args.doc, args.metrics_dir, check=args.check)
    except TrackingOutOfDateError as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"tracking actualizado: {changed} ({args.doc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
