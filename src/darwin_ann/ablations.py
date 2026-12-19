"""Factorial ablation matrix for C1 (T-205).

One base configuration generates every ablation: each condition disables
exactly one mechanism (pruning, diversity, homeostasis or TTA) so the effect of
that mechanism is isolated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

from darwin_ann.config import PlasticityConfig

CONDITIONS = ("C1", "C1-poda", "C1-diversidad", "C1-homeostasis", "C1-TTA")


@dataclass(frozen=True)
class AblationSpec:
    """Mechanism switches for one ablation condition."""

    name: str
    sparsity: float
    mask_ratio: float
    homeostasis: bool
    tta: bool

    def __post_init__(self) -> None:
        if self.name not in CONDITIONS:
            raise ValueError(f"Condición desconocida: {self.name!r}")
        if not 0.0 <= self.sparsity <= 0.9:
            raise ValueError("sparsity debe estar en [0, 0.9]")
        if not 0.0 <= self.mask_ratio <= 1.0:
            raise ValueError("mask_ratio debe estar en [0, 1]")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_ablations(base: PlasticityConfig, *, tta: bool = True) -> tuple[AblationSpec, ...]:
    """Return the five conditions: the full C1 and one ablation per mechanism."""

    return (
        AblationSpec("C1", base.sparsity, base.mask_ratio, base.homeostasis, tta),
        AblationSpec("C1-poda", 0.0, base.mask_ratio, base.homeostasis, tta),
        AblationSpec("C1-diversidad", base.sparsity, 0.0, base.homeostasis, tta),
        AblationSpec("C1-homeostasis", base.sparsity, base.mask_ratio, False, tta),
        AblationSpec("C1-TTA", base.sparsity, base.mask_ratio, base.homeostasis, False),
    )


def ablation_plasticity_config(
    base: PlasticityConfig,
    spec: AblationSpec,
) -> PlasticityConfig:
    """Return the plasticity config for one ablation, preserving everything else."""

    return replace(
        base,
        sparsity=spec.sparsity,
        mask_ratio=spec.mask_ratio,
        homeostasis=spec.homeostasis,
    )


def ablation_matrix(base: PlasticityConfig, *, tta: bool = True) -> dict[str, dict[str, object]]:
    """Return a serializable matrix: condition -> spec and resolved plasticity."""

    matrix: dict[str, dict[str, object]] = {}
    for spec in build_ablations(base, tta=tta):
        resolved = asdict(ablation_plasticity_config(base, spec))
        matrix[spec.name] = {
            "spec": spec.to_dict(),
            "plasticity": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in resolved.items()
            },
        }
    return matrix


def spec_by_name(name: str, base: PlasticityConfig, *, tta: bool = True) -> AblationSpec:
    """Return one condition by name or raise for an unknown label."""

    for spec in build_ablations(base, tta=tta):
        if spec.name == name:
            return spec
    raise ValueError(f"Condición desconocida: {name!r}")
