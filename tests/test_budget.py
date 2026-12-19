"""Contract tests for a-priori GPU-hour accounting (T-501)."""

from __future__ import annotations

import pytest

from darwin_ann.budget import (
    BudgetEntry,
    build_budget,
    check_budget,
    gpu_hours,
)


def _entry(**overrides: object) -> BudgetEntry:
    values: dict[str, object] = {
        "condition": "C0",
        "trials": 10,
        "folds": 5,
        "epochs": 3,
        "seconds_per_epoch": 90.0,
    }
    values.update(overrides)
    return BudgetEntry(**values)  # type: ignore[arg-type]


def test_gpu_hours_conversion() -> None:
    assert gpu_hours(3600) == pytest.approx(1.0)
    assert gpu_hours(0) == 0.0
    with pytest.raises(ValueError, match="negativo"):
        gpu_hours(-1)


def test_entry_computes_fits_and_gpu_hours() -> None:
    entry = _entry()

    assert entry.fits == 50
    assert entry.gpu_hours == pytest.approx(3.75)
    assert entry.to_dict()["gpu_hours"] == pytest.approx(3.75)


def test_entry_validates_its_fields() -> None:
    with pytest.raises(ValueError, match="condition"):
        _entry(condition=" ")
    with pytest.raises(ValueError, match="trials"):
        _entry(trials=0)
    with pytest.raises(ValueError, match="seconds_per_epoch"):
        _entry(seconds_per_epoch=0.0)


def test_build_budget_aggregates_by_condition() -> None:
    table = build_budget(
        [
            _entry(condition="C0"),
            _entry(condition="C1", seconds_per_epoch=180.0),
            {
                "condition": "AdvTrain",
                "trials": 5,
                "folds": 5,
                "epochs": 2,
                "seconds_per_epoch": 60.0,
            },
        ]
    )

    assert table.by_condition["C0"] == pytest.approx(3.75)
    assert table.by_condition["C1"] == pytest.approx(7.5)
    assert table.by_condition["AdvTrain"] == pytest.approx(5 * 5 * 2 * 60 / 3600)
    assert table.total_gpu_hours == pytest.approx(sum(table.by_condition.values()))
    assert list(table.to_dict()["by_condition"]) == ["AdvTrain", "C0", "C1"]


def test_build_budget_rejects_empty_or_duplicate_conditions() -> None:
    with pytest.raises(ValueError, match="vacío"):
        build_budget([])
    with pytest.raises(ValueError, match="una sola vez"):
        build_budget([_entry(), _entry()])


def test_check_budget_reports_fit_and_remaining() -> None:
    table = build_budget([_entry(), _entry(condition="C1")])

    verdict = check_budget(table, budget_gpu_hours=80.0)

    assert verdict.fits is True
    assert verdict.total_gpu_hours == pytest.approx(7.5)
    assert verdict.remaining_gpu_hours == pytest.approx(72.5)
    assert verdict.reduction_factor == pytest.approx(1.0)
    assert verdict.to_dict()["fits"] is True


def test_check_budget_proposes_a_reduction_when_over() -> None:
    table = build_budget([_entry(), _entry(condition="C1")])

    verdict = check_budget(table, budget_gpu_hours=3.0)

    assert verdict.fits is False
    assert verdict.remaining_gpu_hours == pytest.approx(-4.5)
    assert verdict.reduction_factor == pytest.approx(2.5)


def test_check_budget_rejects_invalid_budget() -> None:
    table = build_budget([_entry()])

    with pytest.raises(ValueError, match="budget_gpu_hours"):
        check_budget(table, budget_gpu_hours=0.0)
