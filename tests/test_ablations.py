"""Contract tests for the C1 factorial ablation matrix (T-205)."""

from __future__ import annotations

import pytest

from darwin_ann.ablations import (
    CONDITIONS,
    AblationSpec,
    ablation_matrix,
    ablation_plasticity_config,
    build_ablations,
    spec_by_name,
)
from darwin_ann.config import PlasticityConfig

BASE = PlasticityConfig(sparsity=0.3, mask_ratio=0.1, homeostasis=True, source_exp_id="EXP-C0")


def test_build_ablations_returns_the_five_conditions() -> None:
    specs = build_ablations(BASE)

    assert tuple(spec.name for spec in specs) == CONDITIONS
    assert len(specs) == 5


def test_each_ablation_disables_exactly_one_mechanism() -> None:
    full, no_pruning, no_diversity, no_homeostasis, no_tta = build_ablations(BASE)

    assert full.sparsity == pytest.approx(0.3)
    assert full.mask_ratio == pytest.approx(0.1)
    assert full.homeostasis is True
    assert full.tta is True

    assert no_pruning.sparsity == 0.0
    assert no_pruning.mask_ratio == full.mask_ratio
    assert no_pruning.homeostasis == full.homeostasis

    assert no_diversity.mask_ratio == 0.0
    assert no_diversity.sparsity == full.sparsity

    assert no_homeostasis.homeostasis is False
    assert no_homeostasis.sparsity == full.sparsity

    assert no_tta.tta is False
    assert no_tta.homeostasis == full.homeostasis


def test_ablation_plasticity_config_preserves_unrelated_fields() -> None:
    spec = spec_by_name("C1-poda", BASE)

    resolved = ablation_plasticity_config(BASE, spec)

    assert resolved.sparsity == 0.0
    assert resolved.mask_ratio == BASE.mask_ratio
    assert resolved.homeostasis == BASE.homeostasis
    assert resolved.source_exp_id == "EXP-C0"


def test_ablation_matrix_is_serializable_and_complete() -> None:
    matrix = ablation_matrix(BASE)

    assert set(matrix) == set(CONDITIONS)
    for entry in matrix.values():
        assert set(entry) == {"spec", "plasticity"}
        assert entry["spec"]["name"]
        assert "sparsity" in entry["plasticity"]


def test_spec_by_name_rejects_unknown_conditions() -> None:
    with pytest.raises(ValueError, match="desconocida"):
        spec_by_name("C1-inventada", BASE)


def test_ablation_spec_validates_ranges_and_names() -> None:
    with pytest.raises(ValueError, match="desconocida"):
        AblationSpec("C9", 0.3, 0.1, True, True)
    with pytest.raises(ValueError, match="sparsity"):
        AblationSpec("C1", 1.0, 0.1, True, True)
    with pytest.raises(ValueError, match="mask_ratio"):
        AblationSpec("C1", 0.3, 2.0, True, True)
