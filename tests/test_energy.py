"""Contract tests for energy and CO2e estimation (T-502)."""

from __future__ import annotations

import pytest

from darwin_ann.energy import (
    EnergyEstimate,
    carbon_kg,
    energy_kwh,
    estimate_energy,
    estimate_interval,
)


def test_energy_conversion() -> None:
    assert energy_kwh(200.0, 3600.0) == pytest.approx(0.2)
    assert energy_kwh(0.0, 3600.0) == 0.0
    assert energy_kwh(200.0, 0.0) == 0.0


def test_energy_applies_pue() -> None:
    assert energy_kwh(200.0, 3600.0, pue=1.5) == pytest.approx(0.3)


def test_energy_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="power_watts"):
        energy_kwh(-1.0, 10.0)
    with pytest.raises(ValueError, match="seconds"):
        energy_kwh(10.0, -1.0)
    with pytest.raises(ValueError, match="pue"):
        energy_kwh(10.0, 10.0, pue=0.9)


def test_carbon_conversion() -> None:
    assert carbon_kg(0.2, 400.0) == pytest.approx(0.08)
    with pytest.raises(ValueError, match="grid_intensity"):
        carbon_kg(0.2, -1.0)


def test_estimate_reports_carbon_only_with_a_factor() -> None:
    with_factor = estimate_energy(1.0, power_watts=200.0, grid_intensity_g_per_kwh=400.0)
    without_factor = estimate_energy(1.0, power_watts=200.0)

    assert with_factor.kwh == pytest.approx(0.2)
    assert with_factor.kg_co2e == pytest.approx(0.08)
    assert without_factor.kg_co2e is None
    assert without_factor.to_dict()["kg_co2e"] is None


def test_estimate_marks_whether_power_was_measured() -> None:
    estimated = estimate_energy(1.0, power_watts=200.0)
    measured = estimate_energy(1.0, power_watts=200.0, measured_power=True)

    assert estimated.measured_power is False
    assert measured.measured_power is True


def test_estimate_interval_is_ordered() -> None:
    low, high = estimate_interval(1.0, low_power_watts=100.0, high_power_watts=200.0)

    assert low == pytest.approx(0.1)
    assert high == pytest.approx(0.2)
    with pytest.raises(ValueError, match="superar"):
        estimate_interval(1.0, low_power_watts=200.0, high_power_watts=100.0)


def test_energy_estimate_validates_its_fields() -> None:
    with pytest.raises(ValueError, match="pue"):
        EnergyEstimate(
            kwh=0.1,
            kg_co2e=None,
            power_watts=100.0,
            seconds=3600.0,
            pue=0.5,
            grid_intensity_g_per_kwh=None,
            measured_power=False,
        )
