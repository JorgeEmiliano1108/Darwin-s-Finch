#!/usr/bin/env python3
"""Print the a-priori GPU-hour budget and whether it fits the declared cap."""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from darwin_ann.budget import BudgetEntry, build_budget, check_budget


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="YAML de presupuesto")
    parser.add_argument("--budget-gpu-hours", type=float, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Escribe el reporte JSON en esta ruta",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    conditions = payload.get("conditions") or {}
    if not conditions:
        raise SystemExit("El YAML debe declarar conditions")

    entries = [BudgetEntry(condition=name, **values) for name, values in conditions.items()]
    table = build_budget(entries)
    budget = (
        args.budget_gpu_hours
        if args.budget_gpu_hours is not None
        else float(payload.get("budget_gpu_hours", 80.0))
    )
    verdict = check_budget(table, budget_gpu_hours=budget)
    report = {
        "entries": [entry.to_dict() for entry in entries],
        "table": table.to_dict(),
        "verdict": verdict.to_dict(),
    }
    text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0 if verdict.fits else 1


if __name__ == "__main__":
    raise SystemExit(main())
