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

from darwin_ann.attack import (
    ATTACK_RUN_SCHEMA_VERSION,
    AdversarialExamples,
    load_cached_examples,
)
from darwin_ann.model import predict_logits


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
