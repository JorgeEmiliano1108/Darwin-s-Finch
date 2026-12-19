"""Contract tests for C1 structural pruning and synaptic diversity (ADR-0001/0003)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from torch import nn

from darwin_ann.artifacts import ArtifactCollisionError
from darwin_ann.config import ModelConfig, PlasticityConfig
from darwin_ann.model import build_c0
from darwin_ann.plasticity import (
    MaskedLinear,
    apply_homeostasis,
    apply_structural_pruning,
    apply_synaptic_diversity,
    build_c1,
    load_masks,
    save_masks,
    wrap_with_masks,
)


def _mock_model() -> nn.Module:
    torch.manual_seed(3)
    return build_c0(ModelConfig(use_mock=True, num_labels=2))


def _state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


class _BertLike(nn.Module):
    """Minimal DNABERT-2-shaped model: 13 encoder layers plus embeddings."""

    def __init__(self) -> None:
        super().__init__()
        self.bert = nn.Module()
        self.bert.embeddings = nn.Linear(4, 4)
        self.bert.encoder = nn.Module()
        self.bert.encoder.layer = nn.ModuleList([nn.Linear(4, 4) for _ in range(13)])
        self.classifier = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


def test_pruning_zeroes_exact_magnitude_count() -> None:
    model = _mock_model()
    result = apply_structural_pruning(model, sparsity=0.25)

    assert result.n_eligible == 16 * 16
    assert result.n_pruned == 64
    assert isinstance(result.model.encoder, MaskedLinear)
    assert int((~result.model.encoder.mask).sum()) == 64
    assert set(result.masks) == {"encoder"}


def test_pruning_excludes_embeddings_classifier_and_biases() -> None:
    model = _mock_model()
    before = _state(model)
    result = apply_structural_pruning(model, sparsity=0.5)

    assert isinstance(result.model.encoder, MaskedLinear)
    assert not isinstance(result.model.embedding, MaskedLinear)
    assert not isinstance(result.model.classifier, MaskedLinear)
    assert torch.equal(result.model.embedding.weight, before["embedding.weight"])
    assert torch.equal(result.model.classifier.weight, before["classifier.weight"])
    assert torch.equal(result.model.encoder.bias, before["encoder.bias"])
    assert torch.equal(result.model.classifier.bias, before["classifier.bias"])


def test_pruning_keeps_only_encoder_layers_one_to_eleven() -> None:
    result = apply_structural_pruning(_BertLike(), sparsity=0.5)

    expected = {f"bert.encoder.layer.{index}" for index in range(1, 12)}
    assert set(result.masks) == expected


def test_pruning_does_not_mutate_the_input_model() -> None:
    model = _mock_model()
    before = _state(model)

    apply_structural_pruning(model, sparsity=0.5)

    assert not isinstance(model.encoder, MaskedLinear)
    assert _state(model).keys() == before.keys()
    for name, tensor in _state(model).items():
        assert torch.equal(tensor, before[name])


def test_pruning_rejects_invalid_arguments() -> None:
    model = _mock_model()

    with pytest.raises(ValueError, match="sparsity"):
        apply_structural_pruning(model, sparsity=1.0)
    with pytest.raises(ValueError, match="schedule"):
        apply_structural_pruning(model, sparsity=0.1, schedule="random")


def test_masks_roundtrip_and_are_write_once(tmp_path: Path) -> None:
    result = apply_structural_pruning(_mock_model(), sparsity=0.25)
    path = tmp_path / "pruning_masks.pt"

    save_masks(path, result.masks)
    loaded = load_masks(path)

    assert set(loaded) == set(result.masks)
    for name, mask in result.masks.items():
        assert loaded[name].dtype == torch.bool
        assert torch.equal(loaded[name], mask)

    save_masks(path, result.masks)

    other = apply_structural_pruning(_mock_model(), sparsity=0.5).masks
    with pytest.raises(ArtifactCollisionError):
        save_masks(path, other)


def test_load_masks_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_masks(tmp_path / "absent.pt")


def test_synaptic_diversity_is_deterministic_per_seed() -> None:
    pruned = apply_structural_pruning(_mock_model(), sparsity=0.25)

    first = apply_synaptic_diversity(pruned, noise_std=0.02, mask_ratio=0.2, seed=11)
    second = apply_synaptic_diversity(pruned, noise_std=0.02, mask_ratio=0.2, seed=11)
    different = apply_synaptic_diversity(pruned, noise_std=0.02, mask_ratio=0.2, seed=12)

    assert torch.equal(first.model.encoder.weight, second.model.encoder.weight)
    assert torch.equal(first.masks["encoder"], second.masks["encoder"])
    assert not torch.equal(first.model.encoder.weight, different.model.encoder.weight)


def test_synaptic_diversity_only_touches_surviving_synapses() -> None:
    pruned = apply_structural_pruning(_mock_model(), sparsity=0.25)
    before = _state(pruned.model)

    result = apply_synaptic_diversity(pruned, noise_std=0.02, mask_ratio=0.3, seed=5)

    effective = result.masks["encoder"]
    pruning = pruned.masks["encoder"]
    assert not bool((effective & ~pruning).any())
    assert int((~effective).sum()) >= int((~pruning).sum())
    assert torch.equal(result.model.encoder.mask, effective)
    assert torch.count_nonzero(result.model.encoder.weight[~effective]) == 0
    assert torch.equal(result.model.encoder.bias, before["encoder.bias"])
    assert torch.equal(result.model.classifier.weight, before["classifier.weight"])
    assert torch.equal(result.model.classifier.bias, before["classifier.bias"])


def test_synaptic_diversity_does_not_mutate_its_input() -> None:
    pruned = apply_structural_pruning(_mock_model(), sparsity=0.25)
    before = _state(pruned.model)

    apply_synaptic_diversity(pruned, noise_std=0.02, mask_ratio=0.3, seed=5)

    for name, tensor in _state(pruned.model).items():
        assert torch.equal(tensor, before[name])


def test_build_c1_composes_pruning_and_diversity() -> None:
    cfg = PlasticityConfig(sparsity=0.25, noise_std=0.02, mask_ratio=0.3)
    result = build_c1(_mock_model(), cfg, seed=9)

    assert result.n_eligible == 16 * 16
    assert result.n_pruned == 64
    assert result.seed == 9
    assert set(result.pruning_masks) == {"encoder"}
    assert set(result.diversity_masks) == {"encoder"}
    assert isinstance(result.model.encoder, MaskedLinear)


def test_wrap_with_masks_rebuilds_the_same_forward() -> None:
    model = _mock_model()
    masks = {
        "encoder": torch.ones(16, 16, dtype=torch.bool),
    }
    wrapped = wrap_with_masks(model, masks)
    inputs = torch.randn(5, 16)

    assert torch.equal(wrapped.encoder(inputs), model.encoder(inputs))

    masks["encoder"][:8] = False
    wrapped = wrap_with_masks(model, masks)
    expected = torch.nn.functional.linear(
        inputs, model.encoder.weight * masks["encoder"], model.encoder.bias
    )
    assert torch.equal(wrapped.encoder(inputs), expected)


def test_wrap_with_masks_rejects_unknown_modules() -> None:
    with pytest.raises(ValueError, match="no corresponde"):
        wrap_with_masks(_mock_model(), {"missing": torch.ones(2, 2, dtype=torch.bool)})


def test_pruning_uses_a_copy_not_the_caller_model() -> None:
    model = _mock_model()
    snapshot = copy.deepcopy(model)
    apply_structural_pruning(model, sparsity=0.5)

    assert torch.equal(model.encoder.weight, snapshot.encoder.weight)
    assert torch.equal(model.classifier.weight, snapshot.classifier.weight)


def _batch() -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1], [1, 1, 2, 2], [3, 3, 4, 4]]),
        "attention_mask": torch.ones(4, 4, dtype=torch.long),
        "labels": torch.tensor([0, 1, 0, 1]),
    }


def test_homeostasis_is_a_noop_at_zero() -> None:
    model = _mock_model().eval()
    batch = _batch()
    with torch.no_grad():
        before = model(**batch).logits

    result = apply_homeostasis(model, coefficient=0.0)

    assert result.layers
    with torch.no_grad():
        after = result.model(**batch).logits
    assert torch.allclose(before, after)
    assert result.observed


def test_homeostasis_changes_activations_without_mutating_the_input() -> None:
    model = _mock_model().eval()
    batch = _batch()
    with torch.no_grad():
        before = model(**batch).logits

    result = apply_homeostasis(model, coefficient=0.9)

    with torch.no_grad():
        after = result.model(**batch).logits
        again = model(**batch).logits
    assert not torch.allclose(before, after)
    assert torch.allclose(before, again)


def test_homeostasis_is_deterministic() -> None:
    model = _mock_model().eval()
    batch = _batch()
    first = apply_homeostasis(model, coefficient=0.5)
    second = apply_homeostasis(model, coefficient=0.5)

    with torch.no_grad():
        assert torch.equal(first.model(**batch).logits, second.model(**batch).logits)
    assert first.observed == second.observed


def test_homeostasis_rejects_invalid_parameters() -> None:
    model = _mock_model()

    with pytest.raises(ValueError, match="coefficient"):
        apply_homeostasis(model, coefficient=1.5)
    with pytest.raises(ValueError, match="target_variance"):
        apply_homeostasis(model, target_variance=0.0)


def test_build_c1_includes_homeostasis_when_configured() -> None:
    cfg = PlasticityConfig(homeostasis=True, homeostasis_coefficient=0.2)

    result = build_c1(_mock_model(), cfg, seed=0)

    assert result.homeostasis is not None
    assert result.homeostasis.layers
    assert result.homeostasis.coefficient == pytest.approx(0.2)
