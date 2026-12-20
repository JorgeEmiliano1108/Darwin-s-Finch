"""Multi-seed trial matrix, execution harness and aggregation (T-404).

The runner is pure except for ``run_matrix``, which receives an ``execute``
callable and a clock. Tests inject both; the CLI injects a subprocess executor.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from darwin_ann.artifacts import write_once_json
from darwin_ann.config import AppConfig, validate_exp_id
from darwin_ann.inference import mean_ci

_TRIAL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class BudgetExceededError(RuntimeError):
    """Raised when the matrix exceeds its declared GPU-hour budget."""


@dataclass(frozen=True)
class TrialSpec:
    """One condition x seed x fold cell."""

    condition: str
    seed: int
    fold: int

    def __post_init__(self) -> None:
        if not self.condition.strip():
            raise ValueError("condition no puede estar vacía")
        if self.seed < 0:
            raise ValueError("seed debe ser mayor o igual que 0")
        if self.fold < 0:
            raise ValueError("fold debe ser mayor o igual que 0")

    @property
    def trial_id(self) -> str:
        return f"{self.condition}-S{self.seed:02d}-F{self.fold:02d}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "condition": self.condition,
            "seed": self.seed,
            "fold": self.fold,
        }


@dataclass(frozen=True)
class TrialRecord:
    """Observed metrics and cost of one executed trial."""

    spec: TrialSpec
    metrics: dict[str, float]
    elapsed_seconds: float

    def __post_init__(self) -> None:
        if self.elapsed_seconds < 0:
            raise ValueError("elapsed_seconds no puede ser negativo")
        if not self.metrics:
            raise ValueError("metrics no puede estar vacío")
        for name, value in self.metrics.items():
            if not name.strip():
                raise ValueError("Cada métrica debe tener nombre")
            if not math.isfinite(float(value)):
                raise ValueError(f"La métrica {name!r} no es finita")

    @property
    def gpu_hours(self) -> float:
        return self.elapsed_seconds / 3600.0

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.spec.to_dict(),
            "metrics": dict(sorted(self.metrics.items())),
            "elapsed_seconds": self.elapsed_seconds,
            "gpu_hours": self.gpu_hours,
        }


@dataclass(frozen=True)
class AggregateResult:
    """Mean, standard deviation and bootstrap interval of one metric.

    ``n`` counts trials; ``unit``/``n_folds`` state that the interval is
    computed over fold means, the independent unit of a grouped split.
    """

    condition: str
    metric: str
    n: int
    mean: float
    std: float
    ci: tuple[float, float]
    total_gpu_hours: float
    unit: str = "fold"
    n_folds: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "metric": self.metric,
            "n": self.n,
            "unit": self.unit,
            "n_folds": self.n_folds,
            "mean": self.mean,
            "std": self.std,
            "ci": list(self.ci),
            "total_gpu_hours": self.total_gpu_hours,
        }


def build_trial_matrix(
    conditions: Iterable[str],
    seeds: Iterable[int],
    folds: Iterable[int],
) -> tuple[TrialSpec, ...]:
    """Return the sorted cartesian product, rejecting duplicates or empties."""

    condition_list = _unique_sorted(conditions, "condition")
    seed_list = _unique_sorted(seeds, "seed")
    fold_list = _unique_sorted(folds, "fold")
    for condition in condition_list:
        if not _TRIAL_ID_RE.match(condition):
            raise ValueError(f"condition inválida para un trial_id: {condition!r}")
    return tuple(
        TrialSpec(condition=condition, seed=seed, fold=fold)
        for condition in condition_list
        for seed in seed_list
        for fold in fold_list
    )


def aggregate_records(
    records: Sequence[TrialRecord],
    *,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[AggregateResult, ...]:
    """Aggregate each metric per condition over folds, not over trials.

    Seeds inside a fold share the same held-out groups, so trials are not
    independent observations. Each fold is reduced to one mean and the
    reported mean, SD and bootstrap interval are computed over those fold
    means. A single fold has a degenerate interval because no between-fold
    variability can be estimated.
    """

    if not records:
        raise ValueError("records no puede estar vacío")

    grouped: dict[tuple[str, str], list[float]] = {}
    fold_values: dict[tuple[str, str, int], list[float]] = {}
    gpu_hours: dict[str, float] = {}
    for record in records:
        gpu_hours[record.spec.condition] = (
            gpu_hours.get(record.spec.condition, 0.0) + record.gpu_hours
        )
        for metric, value in record.metrics.items():
            grouped.setdefault((record.spec.condition, metric), []).append(float(value))
            fold_values.setdefault((record.spec.condition, metric, record.spec.fold), []).append(
                float(value)
            )

    results = []
    for (condition, metric), values in sorted(grouped.items()):
        fold_means = [
            sum(fold) / len(fold)
            for (group_condition, group_metric, _), fold in sorted(fold_values.items())
            if group_condition == condition and group_metric == metric
        ]
        n_folds = len(fold_means)
        mean = sum(fold_means) / n_folds
        std = (
            math.sqrt(sum((value - mean) ** 2 for value in fold_means) / (n_folds - 1))
            if n_folds > 1
            else 0.0
        )
        ci = mean_ci(fold_means, seed=seed, confidence=confidence) if n_folds > 1 else (mean, mean)
        results.append(
            AggregateResult(
                condition=condition,
                metric=metric,
                n=len(values),
                mean=mean,
                std=std,
                ci=ci,
                total_gpu_hours=gpu_hours[condition],
                unit="fold",
                n_folds=n_folds,
            )
        )
    return tuple(results)


def _read_trial_record(path: Path, spec: TrialSpec) -> TrialRecord:
    """Reload a written trial only when its identity and payload are intact.

    Fail-closed: a trial from another spec, a non-numeric metric or a
    ``gpu_hours`` that does not match ``elapsed_seconds`` raises instead of
    being silently reused.
    """

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"El trial {path} no es un objeto JSON")
    for key, expected in spec.to_dict().items():
        if payload.get(key) != expected:
            raise ValueError(
                f"El trial {path} no coincide con la especificación: "
                f"{key}={payload.get(key)!r}, esperado {expected!r}"
            )
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError(f"El trial {path} no declara métricas")
    elapsed = payload.get("elapsed_seconds")
    if isinstance(elapsed, bool) or not isinstance(elapsed, int | float):
        raise ValueError(f"El trial {path} no declara elapsed_seconds numérico")
    record = TrialRecord(
        spec=spec,
        metrics={str(name): float(value) for name, value in metrics.items()},
        elapsed_seconds=float(elapsed),
    )
    recorded_hours = payload.get("gpu_hours")
    if recorded_hours is not None and not math.isclose(
        float(recorded_hours), record.gpu_hours, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError(
            f"El trial {path} declara gpu_hours={recorded_hours} pero "
            f"elapsed_seconds={elapsed} implica {record.gpu_hours}"
        )
    return record


def run_matrix(
    specs: Sequence[TrialSpec],
    execute: Callable[[TrialSpec], Mapping[str, float]],
    *,
    output_dir: str | Path,
    budget_gpu_hours: float | None = None,
    clock: Callable[[], float] = time.perf_counter,
    resume: bool = False,
) -> tuple[TrialRecord, ...]:
    """Execute every trial, persist it write-once and enforce the budget.

    ``execute`` returns the metrics of one trial; the runner measures elapsed
    time (via ``clock``), writes ``trials/{trial_id}.json`` and stops with
    ``BudgetExceededError`` when the accumulated GPU-hours exceed the budget.

    With ``resume=True`` an already written trial is reloaded and validated
    instead of executed, and its GPU-hours count against the budget. Without
    ``resume`` an existing trial aborts before spending any compute.
    """

    if not specs:
        raise ValueError("specs no puede estar vacío")
    if budget_gpu_hours is not None and budget_gpu_hours <= 0:
        raise ValueError("budget_gpu_hours debe ser mayor que 0")
    trial_ids = [spec.trial_id for spec in specs]
    if len(set(trial_ids)) != len(trial_ids):
        raise ValueError("La matriz contiene trials duplicados")

    directory = Path(output_dir)
    records: list[TrialRecord] = []
    total_gpu_hours = 0.0
    for spec in specs:
        trial_path = directory / "trials" / f"{spec.trial_id}.json"
        if trial_path.exists():
            if not resume:
                raise FileExistsError(
                    f"El trial {trial_path} ya existe; relanza con resume=True "
                    "para validarlo y continuar"
                )
            record = _read_trial_record(trial_path, spec)
        else:
            started = clock()
            metrics = execute(spec)
            elapsed = clock() - started
            record = TrialRecord(
                spec=spec,
                metrics={name: float(value) for name, value in metrics.items()},
                elapsed_seconds=elapsed,
            )
            write_once_json(trial_path, record.to_dict())
        records.append(record)
        total_gpu_hours += record.gpu_hours
        if budget_gpu_hours is not None and total_gpu_hours > budget_gpu_hours:
            raise BudgetExceededError(
                f"Presupuesto excedido: {total_gpu_hours:.4f} > {budget_gpu_hours:.4f} GPU-h"
            )

    aggregates = aggregate_records(records)
    write_once_json(
        directory / "aggregates.json",
        {
            "total_gpu_hours": total_gpu_hours,
            "n_trials": len(records),
            "aggregates": [item.to_dict() for item in aggregates],
            "trials": [record.spec.trial_id for record in records],
        },
    )
    return tuple(records)


def load_trial_metrics(
    run_path: str | Path,
    *,
    exp_id: str,
    splits_dir: str | Path | None = None,
) -> dict[str, float]:
    """Read a trial's metrics only when its run manifest proves the identity.

    Fail-closed: a missing manifest, an ``exp_id`` mismatch, a non-successful
    status, a different split directory or non-numeric metrics raise
    ``ValueError`` instead of returning stale numbers.
    """

    run_dir = Path(run_path)
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"No existe el manifiesto del trial: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"El manifiesto {manifest_path} no es un objeto JSON")
    if manifest.get("exp_id") != exp_id:
        raise ValueError(
            f"El manifiesto declara exp_id {manifest.get('exp_id')!r}, esperado {exp_id!r}"
        )
    if manifest.get("status") != "success":
        raise ValueError(f"El trial {exp_id} no terminó con status exitoso")
    if splits_dir is not None:
        recorded = manifest.get("data", {}).get("splits_dir")
        if recorded is None or Path(recorded) != Path(splits_dir):
            raise ValueError(
                f"El trial {exp_id} usó otro split: {recorded!r} != {str(splits_dir)!r}"
            )

    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        raise ValueError(f"No existe metrics.json para el trial {exp_id}")
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"metrics.json del trial {exp_id} debe ser un objeto no vacío")
    metrics: dict[str, float] = {}
    for name, value in payload.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"La métrica {name!r} del trial {exp_id} no es numérica")
        if not math.isfinite(float(value)):
            raise ValueError(f"La métrica {name!r} del trial {exp_id} no es finita")
        metrics[str(name)] = float(value)
    return metrics


def trial_config_payload(
    config: AppConfig,
    *,
    exp_id: str,
    seed: int | None = None,
    splits_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Return a reloadable YAML payload for one trial.

    Section-level ``seed`` and ``exp_id`` are removed because the project
    enforces a single top-level seed and exp_id (ADR-0007).
    """

    if seed is not None and seed < 0:
        raise ValueError("seed debe ser mayor o igual que 0")
    payload = config.to_dict()
    payload["exp_id"] = validate_exp_id(exp_id)
    if seed is not None:
        payload["seed"] = seed
    payload["data"].pop("seed", None)
    payload["training"].pop("seed", None)
    payload["training"].pop("exp_id", None)
    if splits_dir is not None:
        payload["data"]["splits_dir"] = str(splits_dir)
    return payload


def _unique_sorted(values: Iterable[Any], name: str) -> list[Any]:
    items = list(values)
    if not items:
        raise ValueError(f"{name} no puede estar vacío")
    if len(set(items)) != len(items):
        raise ValueError(f"{name} no admite duplicados")
    return sorted(items)
