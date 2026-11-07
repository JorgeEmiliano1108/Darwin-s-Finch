"""Contract tests for the generated tracking table (ADR-0012)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from darwin_ann.tracking import (
    END_MARKER,
    START_MARKER,
    TrackingOutOfDateError,
    load_metrics,
    render_tracking_table,
    update_tracking_file,
)


def _record(exp_id: str, **overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "schema_version": 1,
        "exp_id": exp_id,
        "model": "C0",
        "attack": "FGSM",
        "epsilon": 0.1,
        "iterations": 1,
        "clean_auc": 0.9124,
        "adv_auc": 0.5,
        "asr": 0.25,
        "delta_auc": 0.4124,
        "baseline": {"majority_auc": 0.5, "random_auc": 0.487, "majority_acc": 0.62},
        "sanity_margin": 0.4124,
        "valid": True,
        "status": "Completado",
    }
    values.update(overrides)
    return values


def _metrics_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "metrics"
    directory.mkdir()
    for record in (
        _record("EXP-B"),
        _record("EXP-A", valid=False, status="Pendiente", asr=None, delta_auc=None),
    ):
        (directory / f"{record['exp_id']}.json").write_text(json.dumps(record), encoding="utf-8")
    return directory


def _doc(tmp_path: Path) -> Path:
    path = tmp_path / "ARCHITECTURE.md"
    path.write_text(
        f"# Doc\n\nbefore\n\n{START_MARKER}\nold\n{END_MARKER}\n\nafter\n",
        encoding="utf-8",
    )
    return path


def test_metrics_are_loaded_sorted_and_validated(tmp_path: Path) -> None:
    records = load_metrics(_metrics_dir(tmp_path))

    assert [record["exp_id"] for record in records] == ["EXP-A", "EXP-B"]

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "bad.json").write_text(json.dumps({"exp_id": "X"}), encoding="utf-8")
    with pytest.raises(ValueError, match="claves"):
        load_metrics(broken)


def test_table_is_rendered_with_three_decimals_and_pending_rows(tmp_path: Path) -> None:
    table = render_tracking_table(load_metrics(_metrics_dir(tmp_path)))
    lines = table.splitlines()

    assert lines[0] == START_MARKER
    assert lines[-1] == END_MARKER
    assert "| EXP-A | C0 | FGSM | 0.1 | 1 | 0.912 | — | — | Pendiente |" in table
    assert "| EXP-B | C0 | FGSM | 0.1 | 1 | 0.912 | 0.250 | 0.412 | Completado |" in table


def test_update_only_touches_the_marked_block(tmp_path: Path) -> None:
    doc = _doc(tmp_path)
    metrics = _metrics_dir(tmp_path)

    changed = update_tracking_file(doc, metrics)

    text = doc.read_text(encoding="utf-8")
    assert changed is True
    assert text.startswith("# Doc\n\nbefore\n\n")
    assert text.endswith("\n\nafter\n")
    assert "| EXP-A |" in text
    assert update_tracking_file(doc, metrics, check=True) is False


def test_check_fails_when_the_table_is_stale(tmp_path: Path) -> None:
    doc = _doc(tmp_path)
    metrics = _metrics_dir(tmp_path)
    update_tracking_file(doc, metrics)
    text = doc.read_text(encoding="utf-8").replace("| 0.912 |", "| 0.123 |")
    doc.write_text(text, encoding="utf-8")

    with pytest.raises(TrackingOutOfDateError, match="desactualizada"):
        update_tracking_file(doc, metrics, check=True)


def test_missing_markers_are_rejected(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text("# no markers\n", encoding="utf-8")

    with pytest.raises(ValueError, match="marcadores"):
        update_tracking_file(doc, _metrics_dir(tmp_path))
