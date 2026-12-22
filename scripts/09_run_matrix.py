#!/usr/bin/env python3
"""Plan or execute the condition x seed x fold matrix with a GPU-hour budget."""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from darwin_ann.artifacts import write_once_json, write_once_yaml
from darwin_ann.config import load_config
from darwin_ann.runner import (
    build_trial_matrix,
    load_trial_metrics,
    run_matrix,
    trial_config_payload,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path, help="YAML de la matriz")
    parser.add_argument("--output", type=Path, default=None, help="Sobrescribe output_dir")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Ejecuta cada trial con scripts/02; sin esta bandera solo se planea",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=3600,
        help="Tiempo máximo por trial antes de abortar (por defecto 3600)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Valida y reutiliza los trials ya escritos en lugar de reejecutarlos",
    )
    return parser


def _load_matrix(path: Path) -> dict:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"La matriz {path} debe ser un mapeo YAML")
    for key in ("conditions", "seeds", "folds"):
        if key not in payload:
            raise SystemExit(f"La matriz debe declarar {key!r}")
    conditions = payload["conditions"]
    if not isinstance(conditions, dict) or not conditions:
        raise SystemExit("'conditions' debe ser un mapeo no vacío de nombre a configuración")
    for key in ("seeds", "folds"):
        values = payload[key]
        if not isinstance(values, list) or not values:
            raise SystemExit(f"{key!r} debe ser una lista no vacía")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values
        ):
            raise SystemExit(f"{key!r} solo admite enteros no negativos")
    if "output_dir" not in payload and path.resolve().parent != _PROJECT_ROOT:
        raise SystemExit("La matriz debe declarar 'output_dir' o pasarse --output")
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.timeout_seconds < 1:
        raise SystemExit("--timeout-seconds debe ser mayor que 0")
    matrix = _load_matrix(args.matrix)
    specs = build_trial_matrix(matrix["conditions"], matrix["seeds"], matrix["folds"])
    output = Path(args.output or matrix["output_dir"])

    plan = {
        "n_trials": len(specs),
        "conditions": sorted(matrix["conditions"]),
        "seeds": sorted(matrix["seeds"]),
        "folds": sorted(matrix["folds"]),
        "trials": [spec.trial_id for spec in specs],
    }
    if not args.execute:
        write_once_json(output / "plan.json", plan)
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    base_configs = {name: load_config(Path(path)) for name, path in matrix["conditions"].items()}
    folds_dir = Path(matrix.get("folds_dir", "data/splits_synthetic/folds"))

    def execute(spec: object) -> dict[str, float]:
        base = base_configs[spec.condition]
        exp_id = f"{base.training.exp_id}-S{spec.seed:02d}-F{spec.fold:02d}"
        fold_dir = folds_dir / f"fold_{spec.fold}"
        payload = trial_config_payload(
            base,
            exp_id=exp_id,
            seed=spec.seed,
            splits_dir=fold_dir,
        )
        config_path = output / "configs" / f"{spec.trial_id}.yaml"
        write_once_yaml(config_path, payload)

        try:
            subprocess.run(
                [
                    sys.executable,
                    str(_PROJECT_ROOT / "scripts" / "02_finetune_c0.py"),
                    "--config",
                    str(config_path),
                ],
                check=True,
                timeout=args.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise SystemExit(
                f"El trial {spec.trial_id} excedió {args.timeout_seconds} s; "
                "no se escriben agregados"
            ) from exc
        run_dir = Path(payload["training"]["results_dir"]) / exp_id
        return load_trial_metrics(run_dir, exp_id=exp_id, splits_dir=fold_dir)

    run_matrix(
        specs,
        execute,
        output_dir=output,
        budget_gpu_hours=matrix.get("budget_gpu_hours"),
        resume=args.resume,
    )
    print(f"matriz ejecutada: {len(specs)} trials en {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
