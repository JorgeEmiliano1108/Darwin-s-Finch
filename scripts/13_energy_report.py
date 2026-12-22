#!/usr/bin/env python3
"""Estimate energy and CO2e from the planned GPU-hour budget."""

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

from darwin_ann.budget import BudgetEntry, build_budget
from darwin_ann.energy import estimate_energy, estimate_interval


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="YAML de energía")
    parser.add_argument("--grid-intensity", type=float, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    budget_payload = yaml.safe_load(
        (Path(config.get("budget_config", "configs/budget_synthetic.yaml"))).read_text(
            encoding="utf-8"
        )
    )
    entries = [
        BudgetEntry(condition=name, **values)
        for name, values in (budget_payload.get("conditions") or {}).items()
    ]
    table = build_budget(entries)

    intensity = (
        args.grid_intensity
        if args.grid_intensity is not None
        else config.get("grid_intensity_g_per_kwh")
    )
    estimate = estimate_energy(
        table.total_gpu_hours,
        power_watts=float(config["power_watts"]),
        grid_intensity_g_per_kwh=intensity,
        pue=float(config.get("pue", 1.0)),
        measured_power=bool(config.get("measured_power", False)),
    )
    low, high = config.get("power_range_watts", [config["power_watts"]] * 2)
    interval = estimate_interval(
        table.total_gpu_hours,
        low_power_watts=float(low),
        high_power_watts=float(high),
        pue=float(config.get("pue", 1.0)),
    )
    report = {
        "gpu_hours": table.total_gpu_hours,
        "estimate": estimate.to_dict(),
        "kwh_interval": list(interval),
        "assumptions": {
            "power_watts": "medido" if estimate.measured_power else "estimado",
            "grid_intensity": (
                "proporcionado" if intensity is not None else "N/D: falta factor oficial"
            ),
        },
    }
    text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
