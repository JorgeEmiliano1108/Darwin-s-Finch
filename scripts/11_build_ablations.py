#!/usr/bin/env python3
"""Generate the C1 factorial ablation configs from one base YAML."""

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

from darwin_ann.ablations import ablation_matrix
from darwin_ann.artifacts import write_once_json, write_once_yaml
from darwin_ann.config import load_config
from darwin_ann.runner import trial_config_payload


def _slug(name: str) -> str:
    return name.lower().replace(" ", "-")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="YAML base de C1")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/ablations"),
        help="Directorio de salida (default: results/ablations)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    base = load_config(args.config)
    matrix = ablation_matrix(base.plasticity)

    manifest: dict[str, object] = {
        "base_config": str(args.config),
        "base_exp_id": base.training.exp_id,
        "conditions": {},
    }
    for name, entry in matrix.items():
        exp_id = f"{base.training.exp_id}-{_slug(name)}"
        payload = trial_config_payload(base, exp_id=exp_id)
        payload["plasticity"] = entry["plasticity"]
        config_path = args.output_dir / "configs" / f"{_slug(name)}.yaml"
        write_once_yaml(config_path, payload)
        manifest["conditions"][name] = {
            "exp_id": exp_id,
            "config": str(config_path),
            "spec": entry["spec"],
        }

    write_once_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
