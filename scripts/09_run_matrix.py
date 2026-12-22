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
    TrialSpec,
    build_trial_matrix,
    load_trial_metrics,
    normalize_run_metrics,
    parse_condition_plan,
    run_matrix,
    select_trial_metrics,
    trial_pipeline_payloads,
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
    for name, value in payload["conditions"].items():
        try:
            parse_condition_plan(value)
        except ValueError as exc:
            raise SystemExit(f"Condición {name!r} inválida: {exc}") from exc
    return payload


def _run_script(
    script: str,
    config: Path | None = None,
    *,
    args: list[str] | None = None,
    timeout: int,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(_PROJECT_ROOT / "scripts" / script)]
    if config is not None:
        command += ["--config", str(config)]
    if args:
        command += args
    try:
        return subprocess.run(
            command,
            check=True,
            timeout=timeout,
            capture_output=capture,
            text=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise SystemExit(f"{script} excedió {timeout} s; no se escriben agregados") from exc
    except subprocess.CalledProcessError as exc:
        if exc.stderr:
            raise SystemExit(f"{script} falló:\n{exc.stderr}") from exc
        raise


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

    plans = {name: parse_condition_plan(value) for name, value in matrix["conditions"].items()}
    base_configs = {
        name: (
            plan,
            load_config(plan.train),
            load_config(plan.c1) if plan.c1 is not None else None,
            load_config(plan.attack) if plan.attack is not None else None,
        )
        for name, plan in plans.items()
    }
    folds_dir = Path(matrix.get("folds_dir", "data/splits_synthetic/folds"))
    reference_epsilon = matrix.get("reference_epsilon")
    if any(entry[0].c1 is not None for entry in base_configs.values()) and (
        isinstance(reference_epsilon, bool)
        or not isinstance(reference_epsilon, int | float)
        or reference_epsilon <= 0
    ):
        raise SystemExit(
            "La matriz con condiciones C1 debe declarar 'reference_epsilon' (p. ej. 0.01)"
        )

    def execute(spec: TrialSpec) -> dict[str, float]:
        _plan, train, c1, attack = base_configs[spec.condition]
        fold_dir = folds_dir / f"fold_{spec.fold}"
        payloads = trial_pipeline_payloads(
            train, spec=spec, c1=c1, attack=attack, splits_dir=fold_dir
        )
        paths: dict[str, Path] = {}
        for step, payload in payloads.items():
            path = output / "configs" / f"{spec.trial_id}-{step}.yaml"
            write_once_yaml(path, payload)
            paths[step] = path

        _run_script("02_finetune_c0.py", paths["train"], timeout=args.timeout_seconds)
        train_exp = payloads["train"]["exp_id"]
        if "c1" not in payloads:
            run_dir = Path(payloads["train"]["training"]["results_dir"]) / train_exp
            return normalize_run_metrics(
                load_trial_metrics(run_dir, exp_id=train_exp, splits_dir=fold_dir)
            )

        _run_script("04_run_attacks.py", paths["attack"], timeout=args.timeout_seconds)
        _run_script("03_build_c1.py", paths["c1"], timeout=args.timeout_seconds)
        c1_exp = payloads["c1"]["exp_id"]
        c1_manifest = Path(payloads["c1"]["training"]["results_dir"]) / c1_exp / "run_manifest.json"
        attack_manifest = (
            Path(payloads["attack"]["attack"]["results_dir"])
            / "attack_runs"
            / f"{payloads['attack']['exp_id']}.json"
        )
        completed = _run_script(
            "05_compute_metrics.py",
            args=[
                "--run",
                str(c1_manifest),
                "--attacks",
                str(attack_manifest),
            ],
            timeout=args.timeout_seconds,
            capture=True,
        )
        if completed.stdout is None:
            raise SystemExit("05_compute_metrics.py no produjo salida JSON")
        records = json.loads(completed.stdout)["records"]
        return select_trial_metrics(records, epsilon=float(reference_epsilon))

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
