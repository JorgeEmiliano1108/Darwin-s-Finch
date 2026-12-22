"""Contract tests for C1 structural pruning and synaptic diversity (ADR-0001/0003)."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from darwin_ann.artifacts import ArtifactCollisionError
from darwin_ann.config import PlasticityConfig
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
from tests.support import encode

_LAYER = re.compile(r"encoder\.layer\.(\d+)\.")


def _digest(model: nn.Module) -> str:
    """Hash every parameter buffer without cloning the whole state dict."""

    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _masked_names(model: nn.Module) -> set[str]:
    return {name for name, module in model.named_modules() if isinstance(module, MaskedLinear)}


def _module(model: nn.Module, name: str) -> nn.Module:
    return dict(model.named_modules())[name]


def test_pruning_zeroes_exact_magnitude_count(real_model: nn.Module) -> None:
    result = apply_structural_pruning(real_model, sparsity=0.25)

    assert result.n_eligible > 0
    assert result.n_pruned == math.floor(0.25 * result.n_eligible)
    assert _masked_names(result.model)
    assert sum(int((~mask).sum()) for mask in result.masks.values()) == result.n_pruned
    assert set(result.masks) == _masked_names(result.model)


def test_pruning_excludes_embeddings_classifier_and_biases(real_model: nn.Module) -> None:
    model = real_model
    untouched = (
        "bert.embeddings.word_embeddings.weight",
        "classifier.weight",
        "classifier.bias",
    )
    before = {name: model.state_dict()[name].clone() for name in untouched}
    result = apply_structural_pruning(model, sparsity=0.5)

    wrapped = _masked_names(result.model)
    assert wrapped
    assert not any(name.startswith(("bert.embeddings", "classifier")) for name in wrapped)
    for name, tensor in before.items():
        assert torch.equal(result.model.state_dict()[name], tensor)
    for name in wrapped:
        bias_key = f"{name}.bias"
        if bias_key in model.state_dict():
            assert torch.equal(result.model.state_dict()[bias_key], model.state_dict()[bias_key])


def test_pruning_keeps_only_encoder_layers_one_to_eleven(real_model: nn.Module) -> None:
    result = apply_structural_pruning(real_model, sparsity=0.5)

    layers = {int(_LAYER.search(name).group(1)) for name in result.masks}
    assert layers == set(range(1, 12))
    assert all(name.startswith("bert.encoder.layer.") for name in result.masks)


def test_pruning_does_not_mutate_the_input_model(real_model: nn.Module) -> None:
    model = real_model
    before = _digest(model)

    apply_structural_pruning(model, sparsity=0.5)

    assert not _masked_names(model)
    assert _digest(model) == before


def test_pruning_rejects_invalid_arguments(real_model: nn.Module) -> None:
    with pytest.raises(ValueError, match="sparsity"):
        apply_structural_pruning(real_model, sparsity=1.0)
    with pytest.raises(ValueError, match="schedule"):
        apply_structural_pruning(real_model, sparsity=0.1, schedule="random")


def test_masks_roundtrip_and_are_write_once(tmp_path: Path, real_model: nn.Module) -> None:
    result = apply_structural_pruning(real_model, sparsity=0.25)
    path = tmp_path / "pruning_masks.pt"

    save_masks(path, result.masks)
    loaded = load_masks(path)

    assert set(loaded) == set(result.masks)
    for name, mask in result.masks.items():
        assert loaded[name].dtype == torch.bool
        assert torch.equal(loaded[name], mask)

    save_masks(path, result.masks)

    other = apply_structural_pruning(real_model, sparsity=0.5).masks
    with pytest.raises(ArtifactCollisionError):
        save_masks(path, other)


def test_load_masks_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_masks(tmp_path / "absent.pt")


def test_synaptic_diversity_is_deterministic_per_seed(real_model: nn.Module) -> None:
    pruned = apply_structural_pruning(real_model, sparsity=0.25)
    name = next(iter(pruned.masks))

    first = apply_synaptic_diversity(pruned, noise_std=0.02, mask_ratio=0.2, seed=11)
    first_weight = _module(first.model, name).weight.detach().clone()
    first_mask = first.masks[name].clone()
    del first

    second = apply_synaptic_diversity(pruned, noise_std=0.02, mask_ratio=0.2, seed=11)
    assert torch.equal(_module(second.model, name).weight, first_weight)
    assert torch.equal(second.masks[name], first_mask)
    del second

    different = apply_synaptic_diversity(pruned, noise_std=0.02, mask_ratio=0.2, seed=12)
    assert not torch.equal(_module(different.model, name).weight, first_weight)


def test_synaptic_diversity_only_touches_surviving_synapses(real_model: nn.Module) -> None:
    pruned = apply_structural_pruning(real_model, sparsity=0.25)
    name = next(iter(pruned.masks))
    module = _module(pruned.model, name)
    before_bias = module.bias.detach().clone()
    before_classifier = pruned.model.classifier.weight.detach().clone()

    result = apply_synaptic_diversity(pruned, noise_std=0.02, mask_ratio=0.3, seed=5)

    effective = result.masks[name]
    pruning = pruned.masks[name]
    assert not bool((effective & ~pruning).any())
    assert int((~effective).sum()) >= int((~pruning).sum())
    adapted = _module(result.model, name)
    assert torch.equal(adapted.mask, effective)
    assert torch.count_nonzero(adapted.weight[~effective]) == 0
    assert torch.equal(adapted.bias, before_bias)
    assert torch.equal(result.model.classifier.weight, before_classifier)


def test_synaptic_diversity_does_not_mutate_its_input(real_model: nn.Module) -> None:
    pruned = apply_structural_pruning(real_model, sparsity=0.25)
    before = _digest(pruned.model)

    apply_synaptic_diversity(pruned, noise_std=0.02, mask_ratio=0.3, seed=5)

    assert _digest(pruned.model) == before


def test_build_c1_composes_pruning_and_diversity(real_model: nn.Module) -> None:
    cfg = PlasticityConfig(sparsity=0.25, noise_std=0.02, mask_ratio=0.3)
    result = build_c1(real_model, cfg, seed=9)

    assert result.n_eligible > 0
    assert result.n_pruned == math.floor(0.25 * result.n_eligible)
    assert result.seed == 9
    assert set(result.pruning_masks) == set(result.diversity_masks)
    assert _masked_names(result.model)


def test_wrap_with_masks_rebuilds_the_same_forward(real_model: nn.Module) -> None:
    model = real_model
    pruned = apply_structural_pruning(model, sparsity=0.25)
    name = next(iter(pruned.masks))
    original = _module(model, name)
    inputs = torch.randn(5, original.in_features)

    masks = {name: torch.ones_like(pruned.masks[name])}
    wrapped = _module(wrap_with_masks(model, masks), name)
    assert torch.equal(wrapped(inputs), original(inputs))

    masks[name][:8] = False
    wrapped = _module(wrap_with_masks(model, masks), name)
    expected = torch.nn.functional.linear(inputs, original.weight * masks[name], original.bias)
    assert torch.equal(wrapped(inputs), expected)


def test_wrap_with_masks_rejects_unknown_modules(real_model: nn.Module) -> None:
    with pytest.raises(ValueError, match="no corresponde"):
        wrap_with_masks(real_model, {"missing": torch.ones(2, 2, dtype=torch.bool)})


def test_pruning_uses_a_copy_not_the_caller_model(real_model: nn.Module) -> None:
    model = real_model
    name = next(iter(apply_structural_pruning(model, sparsity=0.5).masks))
    snapshot = model.state_dict()[f"{name}.weight"].clone()

    apply_structural_pruning(model, sparsity=0.5)

    assert torch.equal(model.state_dict()[f"{name}.weight"], snapshot)
    assert not _masked_names(model)


def _batch(tokenizer: Any) -> dict[str, torch.Tensor]:
    encoded = encode(tokenizer, ["ACGTACGTACGTACGTACGT"] * 4, max_length=16)
    return {**encoded, "labels": torch.tensor([0, 1, 0, 1])}


def test_homeostasis_is_a_noop_at_zero(real_model: nn.Module, real_tokenizer: Any) -> None:
    model = real_model.eval()
    batch = _batch(real_tokenizer)
    with torch.no_grad():
        before = model(**batch).logits

    result = apply_homeostasis(model, coefficient=0.0)

    assert result.layers
    with torch.no_grad():
        after = result.model(**batch).logits
    assert torch.allclose(before, after, atol=1e-5)
    assert result.observed


def test_homeostasis_changes_activations_without_mutating_the_input(
    real_model: nn.Module, real_tokenizer: Any
) -> None:
    model = real_model.eval()
    batch = _batch(real_tokenizer)
    with torch.no_grad():
        before = model(**batch).logits

    result = apply_homeostasis(model, coefficient=0.9)

    with torch.no_grad():
        after = result.model(**batch).logits
        again = model(**batch).logits
    assert not torch.allclose(before, after, atol=1e-5)
    assert torch.allclose(before, again, atol=1e-6)


def test_homeostasis_is_deterministic(real_model: nn.Module, real_tokenizer: Any) -> None:
    model = real_model.eval()
    batch = _batch(real_tokenizer)
    first = apply_homeostasis(model, coefficient=0.5)
    second = apply_homeostasis(model, coefficient=0.5)

    with torch.no_grad():
        assert torch.equal(first.model(**batch).logits, second.model(**batch).logits)
    assert first.observed == second.observed


_HOMEOSTASIS_SEQUENCES = [
    "ACGTACGTACGTACGTACGT",
    "ACGTACGTACGTACGTACGA",
    "ACGTACGTACGTACGTACGC",
    "ACGTACGTACGTACGTACGG",
    "ACGTACGTACGTACGTACCA",
    "ACGTACGTACGTACGTACCC",
]


def _logits(model: nn.Module, tokenizer: Any, sequences: list[str]) -> torch.Tensor:
    encoded = encode(tokenizer, sequences, max_length=16)
    with torch.no_grad():
        return model(**encoded).logits


def test_homeostasis_eval_is_invariant_to_batch_composition(
    real_model: nn.Module, real_tokenizer: Any
) -> None:
    regulated = apply_homeostasis(real_model, coefficient=0.5).model.eval()

    full = _logits(regulated, real_tokenizer, _HOMEOSTASIS_SEQUENCES)
    chunks = torch.cat(
        [
            _logits(regulated, real_tokenizer, _HOMEOSTASIS_SEQUENCES[:1]),
            _logits(regulated, real_tokenizer, _HOMEOSTASIS_SEQUENCES[1:4]),
            _logits(regulated, real_tokenizer, _HOMEOSTASIS_SEQUENCES[4:]),
        ]
    )

    assert torch.allclose(full, chunks, atol=1e-5)


def test_homeostasis_statistics_update_only_in_train_mode(
    real_model: nn.Module, real_tokenizer: Any
) -> None:
    regulated = apply_homeostasis(real_model, coefficient=0.5).model
    batch = _batch(real_tokenizer)

    def snapshot() -> dict[str, torch.Tensor]:
        return {
            name: value.clone()
            for name, value in regulated.state_dict().items()
            if "homeostasis" in name
        }

    regulated.train()
    with torch.no_grad():
        regulated(**batch)
    trained = snapshot()
    assert trained

    regulated.eval()
    with torch.no_grad():
        regulated(**batch)
    assert all(torch.equal(value, snapshot()[name]) for name, value in trained.items())

    regulated.train()
    with torch.no_grad():
        regulated(**batch)
    assert any(not torch.equal(value, snapshot()[name]) for name, value in trained.items())


def test_homeostasis_state_roundtrip_preserves_eval_logits(
    real_model: nn.Module, real_tokenizer: Any
) -> None:
    batch = _batch(real_tokenizer)
    first = apply_homeostasis(real_model, coefficient=0.5).model
    first.train()
    with torch.no_grad():
        first(**batch)
    first.eval()
    with torch.no_grad():
        expected = first(**batch).logits

    second = apply_homeostasis(real_model, coefficient=0.5).model
    second.load_state_dict(first.state_dict())
    second.eval()
    with torch.no_grad():
        actual = second(**batch).logits

    assert torch.allclose(expected, actual, atol=1e-6)


def test_homeostasis_rejects_invalid_parameters(real_model: nn.Module) -> None:
    with pytest.raises(ValueError, match="coefficient"):
        apply_homeostasis(real_model, coefficient=1.5)
    with pytest.raises(ValueError, match="target_variance"):
        apply_homeostasis(real_model, target_variance=0.0)


def test_build_c1_includes_homeostasis_when_configured(real_model: nn.Module) -> None:
    cfg = PlasticityConfig(homeostasis=True, homeostasis_coefficient=0.2)

    result = build_c1(real_model, cfg, seed=0)

    assert result.homeostasis is not None
    assert result.homeostasis.layers
    assert result.homeostasis.coefficient == pytest.approx(0.2)
