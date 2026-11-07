"""Build and persist robustness metrics from a run and its C0 attacks.

The report is derived from three immutable artifacts:

- ``results/runs/{exp_id}/run_manifest.json`` (model, weights, config, seed)
- ``results/adversarial/attack_runs/{attack_exp_id}.json`` (C0 generator)
- the cached adversarial artifacts referenced by that manifest

Invalid provenance produces ``valid=false`` records and never publishes ASR or
Delta AUC (ADR-0012).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from torch import nn

from darwin_ann.adversarial_eval import evaluate_on_c0_attacks
from darwin_ann.c1 import load_c1
from darwin_ann.config import ModelConfig
from darwin_ann.metrics import compute_attack_metrics, compute_clean_auc, compute_trivial_baseline
from darwin_ann.model import load_c0
from darwin_ann.runs import sha256_path, write_once_json

METRICS_SCHEMA_VERSION = 1
_PLASTICITY_NAME = "plasticity.json"


def build_metrics_records(
    run_manifest_path: str | Path,
    attack_manifest_path: str | Path,
    *,
    results_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return one clean row and one row per attack, without writing anything."""

    run_path = Path(run_manifest_path)
    manifest = _read_json(run_path)
    _validate_run_manifest(manifest, run_path)

    attack_path = Path(attack_manifest_path)
    attacks = _read_json(attack_path)
    _validate_attack_manifest(attacks, attack_path)

    weights_path = Path(manifest["weights"]["path"])
    current_weights = sha256_path(weights_path)
    recorded_weights = manifest["weights"].get("sha256")
    is_c1 = (weights_path / _PLASTICITY_NAME).exists()
    model_kind = "C1" if is_c1 else "C0"
    source_hash, source_problem = _source_model_hash(
        manifest,
        run_path,
        recorded_weights=recorded_weights,
        is_c1=is_c1,
    )
    cache_dir = Path(results_dir) if results_dir is not None else attack_path.parent.parent

    common: dict[str, Any] = {
        "schema_version": METRICS_SCHEMA_VERSION,
        "model": model_kind,
        "run_manifest": str(run_path),
        "attack_manifest": str(attack_path),
        "weights_sha256": current_weights,
        "generator_model_hash": attacks.get("model_hash"),
        "source_exp_id": attacks.get("source_exp_id"),
    }

    problems = []
    if current_weights is None or current_weights != recorded_weights:
        problems.append("weights_changed")
    if source_problem is not None:
        problems.append(source_problem)
    if attacks.get("model_hash") != source_hash:
        problems.append("attack_generator_mismatch")
    if problems:
        return _invalid_records(
            manifest,
            attacks,
            common=common,
            reason=",".join(problems),
        )

    model = _load_model(manifest, weights_path, is_c1)
    records = _evaluate_records(
        model,
        manifest,
        attacks,
        cache_dir,
        common=common,
    )
    return records


def write_metrics_records(
    records: list[dict[str, Any]],
    metrics_dir: str | Path,
) -> list[Path]:
    """Write each record once under ``results/metrics/{exp_id}.json``."""

    if not records:
        raise ValueError("No hay métricas para escribir")
    directory = Path(metrics_dir)
    paths = []
    for record in records:
        exp_id = record.get("exp_id")
        if not isinstance(exp_id, str) or not exp_id:
            raise ValueError("Cada métrica necesita un exp_id")
        paths.append(write_once_json(directory / f"{exp_id}.json", record))
    return paths


def metric_id(model_exp_id: str, attack: str, epsilon: float, iterations: int) -> str:
    """Return a stable, filesystem-safe id for one model/attack row."""

    return f"{model_exp_id}-{attack.upper()}-e{epsilon:g}-i{iterations}"


def _evaluate_records(
    model: nn.Module,
    manifest: dict[str, Any],
    attacks: dict[str, Any],
    cache_dir: Path,
    *,
    common: dict[str, Any],
) -> list[dict[str, Any]]:
    evaluations = evaluate_on_c0_attacks(
        model,
        common["attack_manifest"],
        results_dir=cache_dir,
        device=manifest["config"].get("training", {}).get("device", "auto"),
    )
    if not evaluations:
        raise ValueError("El manifiesto de ataques no produjo evaluaciones")
    labels = evaluations[0].labels
    clean_logits = evaluations[0].clean_logits
    clean_auc = compute_clean_auc(clean_logits, labels)
    baseline = compute_trivial_baseline(labels, seed=int(manifest["seed"]))
    n_clean_correct = int((clean_logits.argmax(dim=-1) == labels).sum().item())
    sanity_passed = clean_auc > float(baseline["majority_auc"]) and n_clean_correct > 0
    valid = True

    clean_record = {
        **common,
        "exp_id": manifest["exp_id"],
        "attack": "None",
        "epsilon": 0.0,
        "iterations": 0,
        "clean_auc": clean_auc,
        "adv_auc": clean_auc,
        "asr": 0.0,
        "delta_auc": 0.0,
        "n_clean_correct": n_clean_correct,
        "n_total": int(labels.numel()),
        "baseline": baseline,
        "sanity_margin": clean_auc - 0.5,
        "sanity_passed": sanity_passed,
        "valid": valid,
        "status": "Completado" if valid else "Pendiente",
    }
    records = [clean_record]

    for evaluation in evaluations:
        metrics = compute_attack_metrics(
            clean_logits,
            evaluation.adv_logits,
            labels,
        )
        row_valid = metrics.n_clean_correct > 0
        records.append(
            {
                **common,
                "exp_id": metric_id(
                    manifest["exp_id"],
                    evaluation.attack,
                    evaluation.epsilon,
                    evaluation.iterations,
                ),
                "attack": evaluation.attack.upper(),
                "epsilon": evaluation.epsilon,
                "iterations": evaluation.iterations,
                "clean_auc": metrics.clean_auc,
                "adv_auc": metrics.adv_auc,
                "asr": metrics.asr if row_valid else None,
                "delta_auc": metrics.delta_auc if row_valid else None,
                "n_clean_correct": metrics.n_clean_correct,
                "n_total": metrics.n_total,
                "baseline": baseline,
                "sanity_margin": metrics.clean_auc - 0.5,
                "sanity_passed": sanity_passed,
                "valid": row_valid,
                "status": "Completado" if row_valid else "Pendiente",
            }
        )
    return records


def _invalid_records(
    manifest: dict[str, Any],
    attacks: dict[str, Any],
    *,
    common: dict[str, Any],
    reason: str,
) -> list[dict[str, Any]]:
    base = {
        **common,
        "clean_auc": None,
        "adv_auc": None,
        "asr": None,
        "delta_auc": None,
        "n_clean_correct": None,
        "n_total": None,
        "baseline": None,
        "sanity_margin": None,
        "sanity_passed": False,
        "valid": False,
        "status": "Pendiente",
        "reason": reason,
    }
    records = [
        {
            **base,
            "exp_id": manifest["exp_id"],
            "attack": "None",
            "epsilon": 0.0,
            "iterations": 0,
        }
    ]
    for run in attacks["runs"]:
        records.append(
            {
                **base,
                "exp_id": metric_id(
                    manifest["exp_id"],
                    str(run["attack"]),
                    float(run["epsilon"]),
                    int(run["iterations"]),
                ),
                "attack": str(run["attack"]).upper(),
                "epsilon": float(run["epsilon"]),
                "iterations": int(run["iterations"]),
            }
        )
    return records


def _source_model_hash(
    manifest: dict[str, Any],
    run_path: Path,
    *,
    recorded_weights: str | None,
    is_c1: bool,
) -> tuple[str | None, str | None]:
    if not is_c1:
        return recorded_weights, None

    source_exp_id = manifest.get("training", {}).get("source_exp_id")
    if not source_exp_id:
        return None, "missing_source_exp_id"
    source_manifest = run_path.parent.parent / source_exp_id / "run_manifest.json"
    if not source_manifest.exists():
        return None, "missing_source_manifest"
    source = _read_json(source_manifest)
    source_hash = source.get("weights", {}).get("sha256")
    if not isinstance(source_hash, str):
        return None, "missing_source_weights"
    return source_hash, None


def _load_model(manifest: dict[str, Any], weights_path: Path, is_c1: bool) -> nn.Module:
    model_payload = manifest.get("config", {}).get("model")
    if not isinstance(model_payload, dict):
        raise ValueError("El run manifest no declara config.model")
    model_cfg = ModelConfig(**model_payload)
    if is_c1:
        return load_c1(model_cfg, weights_path)
    return load_c0(model_cfg, weights_path)


def _validate_run_manifest(manifest: dict[str, Any], path: Path) -> None:
    if manifest.get("schema_version") != 1:
        raise ValueError(f"El run manifest {path} tiene un esquema desconocido")
    if manifest.get("status") != "success":
        raise ValueError(f"El run {manifest.get('exp_id')} no terminó con éxito")
    weights = manifest.get("weights")
    if not isinstance(weights, dict) or not weights.get("path"):
        raise ValueError(f"El run manifest {path} no declara pesos")


def _validate_attack_manifest(manifest: dict[str, Any], path: Path) -> None:
    if manifest.get("schema_version") != 1:
        raise ValueError(f"El manifiesto de ataques {path} tiene un esquema desconocido")
    runs = manifest.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError(f"El manifiesto de ataques {path} no contiene ataques")
    if not manifest.get("model_hash") or not manifest.get("split_hash"):
        raise ValueError(f"El manifiesto de ataques {path} no declara hashes")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} no contiene un objeto JSON")
    return payload


__all__ = [
    "build_metrics_records",
    "metric_id",
    "write_metrics_records",
]
