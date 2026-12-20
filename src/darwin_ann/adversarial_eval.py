"""Evaluate C1 on the adversarial examples generated for C0 (ADR-0004).

C1 never regenerates attacks. It consumes the cached ``adv_input_ids`` of the
source C0 and predicts on the exact same examples, so the C0/C1 comparison is
paired and reproducible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from darwin_ann.adaptation import MahalanobisDetector, selective_tta_batch
from darwin_ann.attack import (
    ATTACK_RUN_SCHEMA_VERSION,
    AdversarialExamples,
    load_cached_examples,
)
from darwin_ann.ensemble import combine_ensemble
from darwin_ann.model import extract_features, predict_logits


@dataclass(frozen=True)
class AttackEvaluation:
    """Predictions of one model over one cached adversarial example set."""

    attack: str
    epsilon: float
    iterations: int
    seed: int
    cache_key: str
    labels: torch.Tensor
    clean_logits: torch.Tensor
    adv_logits: torch.Tensor
    clean_preds: torch.Tensor
    adv_preds: torch.Tensor
    record_ids: tuple[str, ...]
    guide_seqs: tuple[str, ...]
    clean_input_ids: torch.Tensor
    adv_input_ids: torch.Tensor
    attention_mask: torch.Tensor

    def __post_init__(self) -> None:
        n_examples = int(self.labels.numel())
        if self.clean_input_ids.shape != self.adv_input_ids.shape:
            raise ValueError("clean_input_ids y adv_input_ids deben compartir forma")
        if self.attention_mask.shape != self.clean_input_ids.shape:
            raise ValueError("attention_mask debe compartir la forma de los input_ids")
        if self.clean_input_ids.dim() != 2 or self.clean_input_ids.size(0) != n_examples:
            raise ValueError(f"clean_input_ids debe tener una fila por ejemplo ({n_examples})")
        for name in ("clean_preds", "adv_preds"):
            if tuple(getattr(self, name).shape) != (n_examples,):
                raise ValueError(f"{name} debe tener forma ({n_examples},)")
        if self.clean_logits.shape[0] != n_examples or self.adv_logits.shape[0] != n_examples:
            raise ValueError("Los logits deben tener una fila por ejemplo")
        for name in ("record_ids", "guide_seqs"):
            if len(getattr(self, name)) != n_examples:
                raise ValueError(f"{name} debe tener {n_examples} elementos")

    @property
    def n_examples(self) -> int:
        return int(self.labels.numel())

    @property
    def groups(self) -> tuple[str, ...]:
        """Independent resampling unit: the unique guide sequence."""

        return self.guide_seqs


@dataclass(frozen=True)
class EnsembleAttackEvaluation(AttackEvaluation):
    """Combined predictions of several members over the same cached attacks."""

    agreement_clean: float
    agreement_adv: float
    mean_std_probabilities_clean: float
    mean_std_probabilities_adv: float

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("agreement_clean", "agreement_adv"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} debe estar en [0, 1]")
        for name in ("mean_std_probabilities_clean", "mean_std_probabilities_adv"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} no puede ser negativo")


def evaluate_adapted_on_c0_attacks(
    model: nn.Module,
    manifest_path: str | Path,
    *,
    detector: MahalanobisDetector,
    confidence_threshold: float | None = None,
    results_dir: str | Path | None = None,
    device: str | torch.device = "auto",
) -> list[AdaptedAttackEvaluation]:
    """Evaluate ``model`` with selective TTA gated by OOD/confidence (C1.2).

    The detector must be fitted on reference (validation) features, never on
    the test examples being evaluated. Clean and adversarial passes are
    gated on their own features and adapted independently.
    """

    evaluations = evaluate_on_c0_attacks(
        model, manifest_path, results_dir=results_dir, device=device
    )
    adapted: list[AdaptedAttackEvaluation] = []
    for evaluation in evaluations:
        clean_features = extract_features(
            model, evaluation.clean_input_ids, evaluation.attention_mask, device=device
        )
        adv_features = extract_features(
            model, evaluation.adv_input_ids, evaluation.attention_mask, device=device
        )
        clean_ood = detector.is_ood(clean_features)
        adv_ood = detector.is_ood(adv_features)
        clean_tta = selective_tta_batch(
            evaluation.clean_logits, is_ood=clean_ood, confidence_threshold=confidence_threshold
        )
        adv_tta = selective_tta_batch(
            evaluation.adv_logits, is_ood=adv_ood, confidence_threshold=confidence_threshold
        )
        adapted.append(
            AdaptedAttackEvaluation(
                attack=evaluation.attack,
                epsilon=evaluation.epsilon,
                iterations=evaluation.iterations,
                seed=evaluation.seed,
                cache_key=evaluation.cache_key,
                labels=evaluation.labels,
                clean_logits=clean_tta.logits,
                adv_logits=adv_tta.logits,
                clean_preds=clean_tta.logits.argmax(dim=-1),
                adv_preds=adv_tta.logits.argmax(dim=-1),
                record_ids=evaluation.record_ids,
                guide_seqs=evaluation.guide_seqs,
                clean_input_ids=evaluation.clean_input_ids,
                adv_input_ids=evaluation.adv_input_ids,
                attention_mask=evaluation.attention_mask,
                ood_fraction_clean=float(clean_ood.float().mean().item()),
                ood_fraction_adv=float(adv_ood.float().mean().item()),
                activated_fraction_clean=float(clean_tta.activated.float().mean().item()),
                activated_fraction_adv=float(adv_tta.activated.float().mean().item()),
                mean_temperature_clean=float(clean_tta.temperatures.mean().item()),
                mean_temperature_adv=float(adv_tta.temperatures.mean().item()),
            )
        )
    return adapted


@dataclass(frozen=True)
class AdaptedAttackEvaluation(AttackEvaluation):
    """Predictions after selective TTA, with its gating diagnostics."""

    ood_fraction_clean: float
    ood_fraction_adv: float
    activated_fraction_clean: float
    activated_fraction_adv: float
    mean_temperature_clean: float
    mean_temperature_adv: float

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in (
            "ood_fraction_clean",
            "ood_fraction_adv",
            "activated_fraction_clean",
            "activated_fraction_adv",
        ):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} debe estar en [0, 1]")
        for name in ("mean_temperature_clean", "mean_temperature_adv"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} debe ser positivo")


def evaluate_ensemble_on_c0_attacks(
    models: list[nn.Module],
    manifest_path: str | Path,
    *,
    results_dir: str | Path | None = None,
    device: str | torch.device = "auto",
    weights: list[float] | None = None,
) -> list[EnsembleAttackEvaluation]:
    """Evaluate every member on the same attacks and combine their logits.

    Members must produce evaluations over identical examples (same labels,
    cache key, record/guide identity and input ids); any divergence fails
    closed instead of silently mixing experiments.
    """

    if len(models) < 2:
        raise ValueError("Un ensemble requiere al menos dos modelos")
    per_model = [
        evaluate_on_c0_attacks(model, manifest_path, results_dir=results_dir, device=device)
        for model in models
    ]
    evaluations: list[EnsembleAttackEvaluation] = []
    for member_evaluations in zip(*per_model, strict=True):
        first = member_evaluations[0]
        for other in member_evaluations[1:]:
            _require_same_examples(first, other)
        clean = combine_ensemble(
            [item.clean_logits for item in member_evaluations], weights=weights
        )
        adv = combine_ensemble([item.adv_logits for item in member_evaluations], weights=weights)
        evaluations.append(
            EnsembleAttackEvaluation(
                attack=first.attack,
                epsilon=first.epsilon,
                iterations=first.iterations,
                seed=first.seed,
                cache_key=first.cache_key,
                labels=first.labels,
                clean_logits=clean.mean_logits,
                adv_logits=adv.mean_logits,
                clean_preds=clean.mean_logits.argmax(dim=-1),
                adv_preds=adv.mean_logits.argmax(dim=-1),
                record_ids=first.record_ids,
                guide_seqs=first.guide_seqs,
                clean_input_ids=first.clean_input_ids,
                adv_input_ids=first.adv_input_ids,
                attention_mask=first.attention_mask,
                agreement_clean=clean.agreement,
                agreement_adv=adv.agreement,
                mean_std_probabilities_clean=float(clean.std_probabilities.mean().item()),
                mean_std_probabilities_adv=float(adv.std_probabilities.mean().item()),
            )
        )
    return evaluations


def _require_same_examples(first: AttackEvaluation, other: AttackEvaluation) -> None:
    same = (
        first.cache_key == other.cache_key
        and first.record_ids == other.record_ids
        and first.guide_seqs == other.guide_seqs
        and torch.equal(first.labels, other.labels)
        and torch.equal(first.clean_input_ids, other.clean_input_ids)
        and torch.equal(first.adv_input_ids, other.adv_input_ids)
        and torch.equal(first.attention_mask, other.attention_mask)
    )
    if not same:
        raise ValueError("Los miembros del ensemble no evaluaron los mismos ejemplos")


def evaluate_on_c0_attacks(
    model: nn.Module,
    manifest_path: str | Path,
    *,
    results_dir: str | Path | None = None,
    device: str | torch.device = "auto",
) -> list[AttackEvaluation]:
    """Evaluate ``model`` over every attack listed in a C0 run manifest."""

    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el manifiesto de ataques: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != ATTACK_RUN_SCHEMA_VERSION:
        raise ValueError("La versión del esquema de ataques no coincide")
    if not isinstance(manifest.get("runs"), list) or not manifest["runs"]:
        raise ValueError(f"El manifiesto {path} no contiene ataques")

    cache_dir = Path(results_dir) if results_dir is not None else path.parent.parent
    model_hash = manifest.get("model_hash")
    split_hash = manifest.get("split_hash")
    if not isinstance(model_hash, str) or not isinstance(split_hash, str):
        raise ValueError(f"El manifiesto {path} no declara los hashes del generador")

    evaluations = []
    for run in manifest["runs"]:
        examples = load_cached_examples(
            cache_dir,
            str(run["cache_key"]),
            expected_model_hash=model_hash,
            expected_split_hash=split_hash,
        )
        evaluations.append(_evaluate_examples(model, examples, device=device))
    return evaluations


def _evaluate_examples(
    model: nn.Module,
    examples: AdversarialExamples,
    *,
    device: str | torch.device,
) -> AttackEvaluation:
    clean_logits = predict_logits(
        model,
        examples.clean_input_ids,
        examples.attention_mask,
        device=device,
    )
    adv_logits = predict_logits(
        model,
        examples.adv_input_ids,
        examples.attention_mask,
        device=device,
    )
    return AttackEvaluation(
        attack=examples.attack,
        epsilon=examples.epsilon,
        iterations=examples.iterations,
        seed=examples.seed,
        cache_key=examples.cache_key,
        labels=examples.labels,
        clean_logits=clean_logits,
        adv_logits=adv_logits,
        clean_preds=clean_logits.argmax(dim=-1),
        adv_preds=adv_logits.argmax(dim=-1),
        record_ids=examples.record_ids,
        guide_seqs=examples.guide_seqs,
        clean_input_ids=examples.clean_input_ids,
        adv_input_ids=examples.adv_input_ids,
        attention_mask=examples.attention_mask,
    )
