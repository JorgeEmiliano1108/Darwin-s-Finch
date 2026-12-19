#!/usr/bin/env python3
"""Render a model card from a run manifest."""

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

from darwin_ann.model_card import render_model_card


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="run_manifest.json")
    parser.add_argument("--metrics", type=Path, default=None, help="Métricas externas opcionales")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/MODEL_CARD.md"),
        help="Ruta de salida (default: docs/MODEL_CARD.md)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = json.loads(args.run.read_text(encoding="utf-8"))
    metrics = (
        json.loads(args.metrics.read_text(encoding="utf-8")) if args.metrics is not None else None
    )
    card = render_model_card(manifest=manifest, metrics=metrics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(card, encoding="utf-8")
    print(f"model card: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
