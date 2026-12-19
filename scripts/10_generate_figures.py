#!/usr/bin/env python3
"""Render the planned figures from metrics JSON, with N/E schematics."""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from darwin_ann.figures import build_figure_specs, figure_manifest, render_figure


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=None, help="JSON de métricas")
    parser.add_argument("--predictions", type=Path, default=None, help="JSON labels/scores")
    parser.add_argument("--calibration", type=Path, default=None, help="JSON de bins")
    parser.add_argument("--ablations", type=Path, default=None, help="JSON condición → AUC")
    parser.add_argument("--risks", type=Path, default=None, help="JSON de riesgos")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/figures"),
        help="Directorio de salida (default: results/figures)",
    )
    return parser


def _load(path: Path | None) -> Any:
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    specs = build_figure_specs(
        metrics=_load(args.metrics),
        predictions=_load(args.predictions),
        calibration=_load(args.calibration),
        ablations=_load(args.ablations),
        risks=_load(args.risks),
    )
    paths = {}
    for spec in specs:
        destination = args.output / spec.file_name()
        render_figure(spec, destination)
        paths[spec.figure_id] = destination

    manifest = figure_manifest(specs, paths)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            [
                {
                    "figure_id": entry["figure_id"],
                    "status": entry["status"],
                    "sha256": entry["sha256"][:12],
                }
                for entry in manifest
            ],
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
