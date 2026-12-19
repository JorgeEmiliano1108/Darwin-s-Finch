"""Energy and CO2e estimation from GPU time (T-502).

Energy is arithmetic from a measured or estimated power draw. Carbon is only
reported when a grid emission factor is supplied: without one the result is
``None`` (N/D), never an invented number.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

SECONDS_PER_HOUR = 3600.0
GRAMS_PER_KILOGRAM = 1000.0


@dataclass(frozen=True)
class EnergyEstimate:
    """Energy and carbon for one compute block."""

    kwh: float
    kg_co2e: float | None
    power_watts: float
    seconds: float
    pue: float
    grid_intensity_g_per_kwh: float | None
    measured_power: bool

    def __post_init__(self) -> None:
        if self.kwh < 0:
            raise ValueError("kwh no puede ser negativo")
        if self.kg_co2e is not None and self.kg_co2e < 0:
            raise ValueError("kg_co2e no puede ser negativo")
        if self.power_watts < 0:
            raise ValueError("power_watts no puede ser negativo")
        if self.seconds < 0:
            raise ValueError("seconds no puede ser negativo")
        if self.pue < 1.0:
            raise ValueError("pue debe ser mayor o igual que 1")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def energy_kwh(power_watts: float, seconds: float, *, pue: float = 1.0) -> float:
    """Return kWh for a power draw held for ``seconds``."""

    if power_watts < 0:
        raise ValueError("power_watts no puede ser negativo")
    if seconds < 0:
        raise ValueError("seconds no puede ser negativo")
    if pue < 1.0:
        raise ValueError("pue debe ser mayor o igual que 1")
    return power_watts * pue * seconds / (SECONDS_PER_HOUR * 1000.0)


def carbon_kg(kwh: float, grid_intensity_g_per_kwh: float) -> float:
    """Return kg CO2e for an energy amount and a grid intensity."""

    if kwh < 0:
        raise ValueError("kwh no puede ser negativo")
    if grid_intensity_g_per_kwh < 0:
        raise ValueError("grid_intensity_g_per_kwh no puede ser negativo")
    return kwh * grid_intensity_g_per_kwh / GRAMS_PER_KILOGRAM


def estimate_energy(
    gpu_hours: float,
    *,
    power_watts: float,
    grid_intensity_g_per_kwh: float | None = None,
    pue: float = 1.0,
    measured_power: bool = False,
) -> EnergyEstimate:
    """Estimate energy (and carbon when a factor exists) for GPU hours."""

    if gpu_hours < 0:
        raise ValueError("gpu_hours no puede ser negativo")
    seconds = gpu_hours * SECONDS_PER_HOUR
    kwh = energy_kwh(power_watts, seconds, pue=pue)
    return EnergyEstimate(
        kwh=kwh,
        kg_co2e=(
            carbon_kg(kwh, grid_intensity_g_per_kwh)
            if grid_intensity_g_per_kwh is not None
            else None
        ),
        power_watts=power_watts,
        seconds=seconds,
        pue=pue,
        grid_intensity_g_per_kwh=grid_intensity_g_per_kwh,
        measured_power=measured_power,
    )


def estimate_interval(
    gpu_hours: float,
    *,
    low_power_watts: float,
    high_power_watts: float,
    pue: float = 1.0,
) -> tuple[float, float]:
    """Return the kWh interval implied by a power range."""

    if low_power_watts < 0 or high_power_watts < 0:
        raise ValueError("La potencia no puede ser negativa")
    if low_power_watts > high_power_watts:
        raise ValueError("low_power_watts no puede superar high_power_watts")
    seconds = gpu_hours * SECONDS_PER_HOUR
    return (
        energy_kwh(low_power_watts, seconds, pue=pue),
        energy_kwh(high_power_watts, seconds, pue=pue),
    )
