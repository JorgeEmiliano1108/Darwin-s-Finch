"""A-priori GPU-hour accounting for the experiment matrix (T-501).

The table is arithmetic, not measurement: trials x folds x epochs x seconds per
epoch. A measured run can replace ``seconds_per_epoch`` with its own value.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

SECONDS_PER_GPU_HOUR = 3600.0


@dataclass(frozen=True)
class BudgetEntry:
    """One condition's planned compute."""

    condition: str
    trials: int
    folds: int
    epochs: int
    seconds_per_epoch: float

    def __post_init__(self) -> None:
        if not self.condition.strip():
            raise ValueError("condition no puede estar vacía")
        for name in ("trials", "folds", "epochs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} debe ser un entero mayor o igual que 1")
        if self.seconds_per_epoch <= 0:
            raise ValueError("seconds_per_epoch debe ser mayor que 0")

    @property
    def fits(self) -> int:
        return self.trials * self.folds

    @property
    def gpu_hours(self) -> float:
        return self.fits * self.epochs * self.seconds_per_epoch / SECONDS_PER_GPU_HOUR

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "fits": self.fits, "gpu_hours": self.gpu_hours}


@dataclass(frozen=True)
class BudgetTable:
    """Aggregated budget by condition and in total."""

    by_condition: dict[str, float]
    total_gpu_hours: float

    def to_dict(self) -> dict[str, object]:
        return {
            "by_condition": dict(sorted(self.by_condition.items())),
            "total_gpu_hours": self.total_gpu_hours,
        }


@dataclass(frozen=True)
class BudgetVerdict:
    """Whether the plan fits the budget and how much to cut if it does not."""

    fits: bool
    total_gpu_hours: float
    budget_gpu_hours: float
    remaining_gpu_hours: float
    reduction_factor: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def gpu_hours(seconds: float) -> float:
    """Convert GPU seconds to GPU hours."""

    if seconds < 0:
        raise ValueError("seconds no puede ser negativo")
    return seconds / SECONDS_PER_GPU_HOUR


def build_budget(entries: Iterable[BudgetEntry | Mapping[str, object]]) -> BudgetTable:
    """Aggregate entries by condition and total."""

    parsed = [
        entry if isinstance(entry, BudgetEntry) else BudgetEntry(**entry) for entry in entries
    ]
    if not parsed:
        raise ValueError("entries no puede estar vacío")
    names = [entry.condition for entry in parsed]
    if len(set(names)) != len(names):
        raise ValueError("Cada condición debe aparecer una sola vez")

    by_condition = {entry.condition: entry.gpu_hours for entry in parsed}
    return BudgetTable(
        by_condition=by_condition,
        total_gpu_hours=sum(by_condition.values()),
    )


def check_budget(
    table: BudgetTable,
    *,
    budget_gpu_hours: float = 80.0,
) -> BudgetVerdict:
    """Compare the table with the budget and propose a reduction factor."""

    if budget_gpu_hours <= 0:
        raise ValueError("budget_gpu_hours debe ser mayor que 0")
    total = table.total_gpu_hours
    return BudgetVerdict(
        fits=total <= budget_gpu_hours,
        total_gpu_hours=total,
        budget_gpu_hours=budget_gpu_hours,
        remaining_gpu_hours=budget_gpu_hours - total,
        reduction_factor=max(1.0, total / budget_gpu_hours),
    )
