"""Regenerate the tracking table from ``results/metrics/*.json`` (ADR-0012)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from darwin_ann.artifacts import write_once

START_MARKER = "<!-- TRACKING:START -->"
END_MARKER = "<!-- TRACKING:END -->"
ALLOWED_STATUS = frozenset({"Pendiente", "En curso", "Completado"})
_REQUIRED_KEYS = frozenset(
    {
        "exp_id",
        "model",
        "attack",
        "epsilon",
        "iterations",
        "clean_auc",
        "asr",
        "delta_auc",
        "baseline",
        "sanity_margin",
        "valid",
        "status",
    }
)

_TABLE_HEADER = (
    "| ID Experimento | Modelo (C0/C1) | Ataque (None/FGSM/PGD) | Epsilon | "
    "Iteraciones | Clean AUC | ASR | Delta AUC | Estado (Pendiente/En curso/Completado) |\n"
    "|---|---|---|---|---|---|---|---|---|\n"
)


class TrackingOutOfDateError(RuntimeError):
    """Raised when ``--check`` finds a stale tracking table."""


def load_metrics(metrics_dir: str | Path) -> list[dict[str, Any]]:
    """Load and validate every metrics record, sorted by ``exp_id``."""

    directory = Path(metrics_dir)
    if not directory.exists():
        raise FileNotFoundError(f"No existe el directorio de métricas: {directory}")

    records = []
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"{path} no contiene un objeto JSON")
        missing = sorted(_REQUIRED_KEYS - set(payload))
        if missing:
            raise ValueError(f"{path} carece de las claves {missing}")
        if payload["status"] not in ALLOWED_STATUS:
            raise ValueError(f"{path} tiene un estado inválido: {payload['status']!r}")
        records.append(payload)

    return sorted(records, key=lambda record: str(record["exp_id"]))


def render_tracking_table(records: list[dict[str, Any]]) -> str:
    """Render the block between the tracking markers."""

    rows = [_render_row(record) for record in records]
    if not rows:
        rows = ["| — | — | — | — | — | — | — | — | Pendiente |"]
    return f"{START_MARKER}\n{_TABLE_HEADER}{''.join(rows)}\n{END_MARKER}"


def update_tracking_file(
    doc_path: str | Path,
    metrics_dir: str | Path,
    *,
    check: bool = False,
) -> bool:
    """Rewrite the tracked block. Returns ``True`` when the file changed.

    With ``check=True`` the file is not written and a stale table raises
    :class:`TrackingOutOfDateError`.
    """

    path = Path(doc_path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el documento de tracking: {path}")

    text = path.read_text(encoding="utf-8")
    if text.count(START_MARKER) != 1 or text.count(END_MARKER) != 1:
        raise ValueError(f"{path} debe contener exactamente un par de marcadores TRACKING")
    start = text.index(START_MARKER)
    end = text.index(END_MARKER) + len(END_MARKER)
    block = render_tracking_table(load_metrics(metrics_dir))
    updated = text[:start] + block + text[end:]

    changed = updated != text
    if check:
        if changed:
            raise TrackingOutOfDateError(
                "La tabla de tracking está desactualizada; ejecuta scripts/06_update_tracking.py"
            )
        return False

    if changed:

        def _writer(tmp: Path) -> None:
            tmp.write_text(updated, encoding="utf-8")

        write_once(path, _writer, force=True)
    return changed


def _render_row(record: dict[str, Any]) -> str:
    status = str(record["status"]) if record["valid"] else "Pendiente"
    return (
        f"| {record['exp_id']} | {record['model']} | {record['attack']} | "
        f"{_number(record['epsilon'])} | {int(record['iterations'])} | "
        f"{_metric(record['clean_auc'])} | {_metric(record['asr'])} | "
        f"{_metric(record['delta_auc'])} | {status} |\n"
    )


def _metric(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value):.3f}"


def _number(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value):g}"
