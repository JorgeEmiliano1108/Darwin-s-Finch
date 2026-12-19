"""Contract tests for reproducible figure specs (T-405)."""

from __future__ import annotations

from pathlib import Path

import pytest

from darwin_ann.figures import (
    NOT_EXECUTED,
    OK,
    build_figure_specs,
    figure_manifest,
    render_figure,
)

PREDICTIONS = {
    "labels": [0, 1, 0, 1, 0, 1],
    "scores": [0.1, 0.9, 0.2, 0.8, 0.4, 0.6],
}


def test_specs_without_data_are_all_not_executed() -> None:
    specs = build_figure_specs()

    assert [spec.figure_id for spec in specs] == [
        "Figura 4.2",
        "Figura 4.3",
        "Figura 4.4",
        "Figura 4.5",
        "Figura 4.6",
        "Figura 4.7",
    ]
    assert all(spec.status == NOT_EXECUTED for spec in specs)
    assert all(not spec.series for spec in specs)


def test_bars_spec_uses_attack_metrics() -> None:
    specs = build_figure_specs(metrics={"asr": 0.2, "delta_auc": 0.1})

    bars = specs[3]
    assert bars.status == OK
    assert bars.categories == ("ASR", "ΔAUC")
    assert bars.series[0].y == pytest.approx((0.2, 0.1))


def test_predictions_produce_roc_and_pr() -> None:
    specs = build_figure_specs(predictions=PREDICTIONS)

    roc, pr = specs[0], specs[1]
    assert roc.status == OK and pr.status == OK
    assert roc.series and pr.series
    for value in roc.series[0].x + roc.series[0].y:
        assert 0.0 <= value <= 1.0


def test_invalid_predictions_are_rejected() -> None:
    with pytest.raises(ValueError, match="dos clases"):
        build_figure_specs(predictions={"labels": [1, 1], "scores": [0.2, 0.8]})
    with pytest.raises(ValueError, match="misma longitud"):
        build_figure_specs(predictions={"labels": [0, 1], "scores": [0.2]})


def test_calibration_skips_empty_bins() -> None:
    bins = [
        {"confidence": 0.1, "accuracy": 0.0},
        {"confidence": None, "accuracy": None},
        {"confidence": 0.9, "accuracy": 1.0},
    ]

    spec = build_figure_specs(calibration=bins)[2]

    assert spec.status == OK
    assert spec.series[0].x == pytest.approx((0.1, 0.9))
    assert build_figure_specs(calibration=[{"confidence": None, "accuracy": None}])[2].status == (
        NOT_EXECUTED
    )


def test_ablations_are_sorted_and_require_clean_auc() -> None:
    spec = build_figure_specs(ablations={"C1": {"clean_auc": 0.8}, "C0": {"clean_auc": 0.7}})[4]

    assert spec.status == OK
    assert spec.categories == ("C0", "C1")
    assert spec.series[0].y == pytest.approx((0.7, 0.8))
    with pytest.raises(ValueError, match="clean_auc"):
        build_figure_specs(ablations={"C1": {}})


def test_risks_feed_the_matrix() -> None:
    risks = [
        {"risk": "Fuga por homología", "probability": 3, "impact": 5},
        {"risk": "Presión de VRAM", "probability": 4, "impact": 3},
    ]

    spec = build_figure_specs(risks=risks)[5]

    assert spec.status == OK
    assert spec.categories == ("Fuga por homología", "Presión de VRAM")
    assert spec.series[0].x == pytest.approx((3.0, 4.0))
    with pytest.raises(ValueError, match="impact"):
        build_figure_specs(risks=[{"risk": "x", "probability": 1}])


def test_render_not_executed_creates_a_labelled_png(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    spec = build_figure_specs()[0]

    path = render_figure(spec, tmp_path / spec.file_name())

    assert path.exists()
    assert path.stat().st_size > 0


def test_render_roc_and_manifest_hash(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    spec = build_figure_specs(predictions=PREDICTIONS)[0]
    path = render_figure(spec, tmp_path / spec.file_name())

    manifest = figure_manifest((spec,), {spec.figure_id: path})

    assert len(manifest) == 1
    assert manifest[0]["status"] == OK
    assert len(manifest[0]["sha256"]) == 64
    assert manifest[0]["path"] == str(path)
