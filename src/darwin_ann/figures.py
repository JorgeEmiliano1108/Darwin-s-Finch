"""Reproducible figure specifications from metrics JSON (T-405).

Specs are pure data: the renderer is the only function that touches
matplotlib, and it imports it lazily. A figure without data is still a spec,
with status ``N/E`` and no invented series.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from darwin_ann.artifacts import sha256_file

OK = "OK"
NOT_EXECUTED = "N/E"


@dataclass(frozen=True)
class FigureSeries:
    """One named series of points."""

    label: str
    x: tuple[float, ...]
    y: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.x) != len(self.y):
            raise ValueError("x e y deben tener la misma longitud")


@dataclass(frozen=True)
class FigureSpec:
    """A figure to render, or an honest placeholder when there is no data."""

    figure_id: str
    title: str
    kind: str
    status: str
    series: tuple[FigureSeries, ...]
    categories: tuple[str, ...]
    source: str

    def __post_init__(self) -> None:
        if self.kind not in {"roc", "pr", "calibration", "bars", "matrix"}:
            raise ValueError(f"kind no soportado: {self.kind}")
        if self.status not in {OK, NOT_EXECUTED}:
            raise ValueError(f"status no soportado: {self.status}")
        if self.status == NOT_EXECUTED and self.series:
            raise ValueError("Una figura N/E no puede tener series")

    def file_name(self) -> str:
        stem = self.figure_id.lower().replace(" ", "_").replace(".", "_")
        return f"{stem}_{self.kind}.png"


def build_figure_specs(
    *,
    metrics: Mapping[str, Any] | None = None,
    predictions: Mapping[str, Any] | None = None,
    calibration: Sequence[Mapping[str, Any]] | None = None,
    ablations: Mapping[str, Mapping[str, Any]] | None = None,
    risks: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[FigureSpec, ...]:
    """Return the six planned figures in fixed order, with N/E when data is absent."""

    return (
        _roc_spec(predictions),
        _pr_spec(predictions),
        _calibration_spec(calibration),
        _asr_spec(metrics),
        _ablation_spec(ablations),
        _risk_spec(risks),
    )


def render_figure(spec: FigureSpec, path: str | Path) -> Path:
    """Render one spec to PNG; an N/E spec becomes a labelled empty schematic."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(6.5, 4.2))
    try:
        if spec.status == NOT_EXECUTED:
            axes.text(
                0.5,
                0.5,
                "N/E\nse generará tras la ejecución empírica",
                ha="center",
                va="center",
                transform=axes.transAxes,
                fontsize=12,
            )
            axes.set_axis_off()
        elif spec.kind in {"roc", "pr"}:
            for series in spec.series:
                axes.plot(series.x, series.y, label=series.label)
            if spec.kind == "roc":
                axes.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
                axes.set_xlabel("FPR")
                axes.set_ylabel("TPR")
            else:
                axes.set_xlabel("Recall")
                axes.set_ylabel("Precisión")
            axes.legend(loc="best")
        elif spec.kind == "calibration":
            axes.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
            for series in spec.series:
                axes.plot(series.x, series.y, marker="o", label=series.label)
            axes.set_xlabel("Confianza media")
            axes.set_ylabel("Exactitud media")
            axes.legend(loc="best")
        elif spec.kind == "bars":
            values = spec.series[0].y if spec.series else ()
            positions = range(len(values))
            axes.bar(positions, values, color="#4c72b0")
            axes.set_xticks(list(positions), list(spec.categories), rotation=20, ha="right")
        else:
            series = spec.series[0]
            axes.scatter(series.x, series.y, color="#c44e52")
            for label, x_value, y_value in zip(spec.categories, series.x, series.y, strict=True):
                axes.annotate(
                    label, (x_value, y_value), fontsize=8, xytext=(4, 4), textcoords="offset points"
                )
            axes.set_xlim(0, 5)
            axes.set_ylim(0, 5)
            axes.set_xlabel("Probabilidad")
            axes.set_ylabel("Impacto")

        axes.set_title(f"{spec.figure_id}. {spec.title}")
        figure.tight_layout()
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=150)
    finally:
        plt.close(figure)
    return Path(path)


def figure_manifest(
    specs: Sequence[FigureSpec],
    paths: Mapping[str, str | Path],
) -> tuple[dict[str, Any], ...]:
    """Return one hash-bearing manifest entry per rendered figure."""

    entries = []
    for spec in specs:
        if spec.figure_id not in paths:
            raise ValueError(f"Falta la ruta de {spec.figure_id}")
        path = Path(paths[spec.figure_id])
        entries.append(
            {
                "figure_id": spec.figure_id,
                "title": spec.title,
                "kind": spec.kind,
                "status": spec.status,
                "source": spec.source,
                "path": str(path),
                "sha256": sha256_file(path),
            }
        )
    return tuple(entries)


def _roc_spec(predictions: Mapping[str, Any] | None) -> FigureSpec:
    if predictions is None:
        return _not_executed("Figura 4.2", "Curva ROC", "roc", "predicciones por ejemplo")
    labels, scores = _prediction_arrays(predictions)
    fpr, tpr, _ = roc_curve(labels, scores)
    return FigureSpec(
        figure_id="Figura 4.2",
        title="Curva ROC",
        kind="roc",
        status=OK,
        series=(FigureSeries("ROC", tuple(fpr.tolist()), tuple(tpr.tolist())),),
        categories=(),
        source="predictions",
    )


def _pr_spec(predictions: Mapping[str, Any] | None) -> FigureSpec:
    if predictions is None:
        return _not_executed(
            "Figura 4.3", "Curva precisión-recall", "pr", "predicciones por ejemplo"
        )
    labels, scores = _prediction_arrays(predictions)
    precision, recall, _ = precision_recall_curve(labels, scores)
    return FigureSpec(
        figure_id="Figura 4.3",
        title="Curva precisión-recall",
        kind="pr",
        status=OK,
        series=(FigureSeries("PR", tuple(recall.tolist()), tuple(precision.tolist())),),
        categories=(),
        source="predictions",
    )


def _calibration_spec(calibration: Sequence[Mapping[str, Any]] | None) -> FigureSpec:
    bins = [
        item
        for item in (calibration or ())
        if item.get("confidence") is not None and item.get("accuracy") is not None
    ]
    if not bins:
        return _not_executed(
            "Figura 4.4", "Diagrama de fiabilidad", "calibration", "bins de calibración"
        )
    return FigureSpec(
        figure_id="Figura 4.4",
        title="Diagrama de fiabilidad",
        kind="calibration",
        status=OK,
        series=(
            FigureSeries(
                "Modelo",
                tuple(float(item["confidence"]) for item in bins),
                tuple(float(item["accuracy"]) for item in bins),
            ),
        ),
        categories=(),
        source="calibration",
    )


def _asr_spec(metrics: Mapping[str, Any] | None) -> FigureSpec:
    if metrics is None or "asr" not in metrics or "delta_auc" not in metrics:
        return _not_executed("Figura 4.5", "ASR y Delta AUC", "bars", "métricas de ataque")
    return FigureSpec(
        figure_id="Figura 4.5",
        title="ASR y Delta AUC",
        kind="bars",
        status=OK,
        series=(
            FigureSeries("valor", (0.0, 1.0), (float(metrics["asr"]), float(metrics["delta_auc"]))),
        ),
        categories=("ASR", "ΔAUC"),
        source="metrics",
    )


def _ablation_spec(ablations: Mapping[str, Mapping[str, Any]] | None) -> FigureSpec:
    if not ablations:
        return _not_executed("Figura 4.6", "Ablaciones", "bars", "AUC por condición")
    conditions = sorted(ablations)
    values = []
    for condition in conditions:
        if "clean_auc" not in ablations[condition]:
            raise ValueError(f"La ablación {condition!r} no declara clean_auc")
        values.append(float(ablations[condition]["clean_auc"]))
    return FigureSpec(
        figure_id="Figura 4.6",
        title="Ablaciones",
        kind="bars",
        status=OK,
        series=(
            FigureSeries("AUC limpio", tuple(float(i) for i in range(len(values))), tuple(values)),
        ),
        categories=tuple(conditions),
        source="ablations",
    )


def _risk_spec(risks: Sequence[Mapping[str, Any]] | None) -> FigureSpec:
    if not risks:
        return _not_executed("Figura 4.7", "Matriz de riesgos", "matrix", "probabilidad e impacto")
    labels = []
    probabilities = []
    impacts = []
    for item in risks:
        for key in ("risk", "probability", "impact"):
            if key not in item:
                raise ValueError(f"El riesgo debe declarar {key!r}")
        labels.append(str(item["risk"]))
        probabilities.append(float(item["probability"]))
        impacts.append(float(item["impact"]))
    return FigureSpec(
        figure_id="Figura 4.7",
        title="Matriz de riesgos",
        kind="matrix",
        status=OK,
        series=(FigureSeries("riesgo", tuple(probabilities), tuple(impacts)),),
        categories=tuple(labels),
        source="risks",
    )


def _prediction_arrays(predictions: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if "labels" not in predictions or "scores" not in predictions:
        raise ValueError("predictions debe declarar labels y scores")
    labels = np.asarray(predictions["labels"], dtype=np.int64)
    scores = np.asarray(predictions["scores"], dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1:
        raise ValueError("labels y scores deben ser vectores de la misma longitud")
    if labels.size == 0:
        raise ValueError("predictions no puede estar vacío")
    if np.unique(labels).size < 2:
        raise ValueError("predictions necesita las dos clases")
    return labels, scores


def _not_executed(figure_id: str, title: str, kind: str, source: str) -> FigureSpec:
    return FigureSpec(
        figure_id=figure_id,
        title=title,
        kind=kind,
        status=NOT_EXECUTED,
        series=(),
        categories=(),
        source=source,
    )
