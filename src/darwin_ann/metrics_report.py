"""Build and persist robustness metrics from a run and its C0 attacks.

The report is derived from three immutable artifacts:

- ``results/runs/{exp_id}/run_manifest.json`` (model, weights, config, seed)
- ``results/adversarial/attack_runs/{attack_exp_id}.json`` (C0 generator)
- the cached adversarial artifacts referenced by that manifest

Invalid provenance produces ``valid=false`` records and never publishes ASR or
Delta AUC (ADR-0012).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from darwin_ann.adaptation import MahalanobisDetector, fit_mahalanobis
from darwin_ann.adversarial_eval import (
    AdaptedAttackEvaluation,
    AttackEvaluation,
    EnsembleAttackEvaluation,
    evaluate_adapted_on_c0_attacks,
    evaluate_ensemble_on_c0_attacks,
    evaluate_on_c0_attacks,
)
from darwin_ann.c1 import load_c1
from darwin_ann.config import DataConfig, model_config_from_payload
from darwin_ann.data import build_dataloaders, load_splits
from darwin_ann.metrics import (
    bootstrap_attack_intervals,
    compute_attack_metrics,
    compute_auprc,
    compute_clean_auc,
    compute_trivial_baseline,
    evaluate_quality_gate,
)
from darwin_ann.model import extract_features, load_c0
from darwin_ann.provenance import (
    ProvenanceError,
    is_c1_checkpoint,
    is_sha256,
    read_json_object,
    verify_attack_manifest,
    verify_run_manifest,
)
from darwin_ann.runs import sha256_path, write_once_json
from darwin_ann.tokenization import build_tokenizer

METRICS_SCHEMA_VERSION = 1


def build_metrics_records(
    run_manifest_path: str | Path,
    attack_manifest_path: str | Path,
    *,
    results_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return one clean row and one row per attack, without writing anything."""

    attack_path = Path(attack_manifest_path)
    attacks = read_json_object(attack_path, code="missing_attack_manifest")
    verify_attack_manifest(attacks, attack_path)

    member = _read_member(Path(run_manifest_path), attacks)
    cache_dir = Path(results_dir) if results_dir is not None else attack_path.parent.parent
    common = _member_common(member, attack_path, attacks)

    if member.problems:
        return _invalid_records(
            member.manifest,
            attacks,
            common=common,
            reason=",".join(member.problems),
        )
    try:
        model = _load_member_model(member)
    except ProvenanceError as exc:
        return _invalid_records(
            member.manifest,
            attacks,
            common=common,
            reason=exc.code,
        )

    evaluations = evaluate_on_c0_attacks(
        model,
        attack_path,
        results_dir=cache_dir,
        device=_member_device(member),
    )
    return _records_from_evaluations(
        evaluations,
        exp_id=str(member.manifest["exp_id"]),
        seed=int(member.manifest["seed"]),
        common=common,
    )


def build_adapted_metrics_records(
    run_manifest_path: str | Path,
    attack_manifest_path: str | Path,
    *,
    results_dir: str | Path | None = None,
    confidence_threshold: float | None = None,
    quantile: float = 0.95,
    reference_loader: Any | None = None,
) -> list[dict[str, Any]]:
    """Return rows for one run evaluated with selective TTA/OOD (C1.2).

    The Mahalanobis detector is fitted on reference features from the
    validation split declared in the run manifest (or ``reference_loader``),
    never on the test examples being evaluated.
    """

    attack_path = Path(attack_manifest_path)
    attacks = read_json_object(attack_path, code="missing_attack_manifest")
    verify_attack_manifest(attacks, attack_path)

    member = _read_member(Path(run_manifest_path), attacks)
    adapted_id = f"{member.manifest['exp_id']}-ADAPTED"
    cache_dir = Path(results_dir) if results_dir is not None else attack_path.parent.parent
    common = _member_common(member, attack_path, attacks)
    common["adaptation"] = {
        "ood_quantile": quantile,
        "confidence_threshold": confidence_threshold,
    }
    pseudo_manifest = {"exp_id": adapted_id}

    if member.problems:
        return _invalid_records(
            pseudo_manifest,
            attacks,
            common=common,
            reason=",".join(member.problems),
        )
    try:
        model = _load_member_model(member)
    except ProvenanceError as exc:
        return _invalid_records(
            pseudo_manifest,
            attacks,
            common=common,
            reason=exc.code,
        )

    device = _member_device(member)
    detector = _fit_reference_detector(
        model, member, reference_loader, quantile=quantile, device=device
    )
    evaluations = evaluate_adapted_on_c0_attacks(
        model,
        attack_path,
        detector=detector,
        confidence_threshold=confidence_threshold,
        results_dir=cache_dir,
        device=device,
    )
    return _records_from_evaluations(
        evaluations,
        exp_id=adapted_id,
        seed=int(member.manifest["seed"]),
        common=common,
    )


def _fit_reference_detector(
    model: nn.Module,
    member: _Member,
    reference_loader: Any | None,
    *,
    quantile: float,
    device: str,
) -> MahalanobisDetector:
    loader = reference_loader if reference_loader is not None else _reference_loader(member)
    feature_parts: list[torch.Tensor] = []
    label_parts: list[torch.Tensor] = []
    for batch in loader:
        feature_parts.append(
            extract_features(model, batch["input_ids"], batch["attention_mask"], device=device)
        )
        label_parts.append(batch["labels"].detach().cpu())
    if not feature_parts:
        raise ValueError("El loader de referencia no contiene batches")
    return fit_mahalanobis(
        torch.cat(feature_parts, dim=0),
        torch.cat(label_parts, dim=0),
        quantile=quantile,
    )


def _reference_loader(member: _Member) -> Any:
    config = member.manifest.get("config", {})
    data_payload = config.get("data")
    model_payload = config.get("model")
    if not isinstance(data_payload, dict) or not isinstance(model_payload, dict):
        raise ValueError("El run manifest no declara config.data/model para ajustar el detector")
    data_cfg = DataConfig(**data_payload)
    tokenizer = build_tokenizer(model_config_from_payload(model_payload))
    loaders = build_dataloaders(load_splits(data_cfg), tokenizer, data_cfg)
    return loaders["val"]


def build_ensemble_metrics_records(
    member_manifest_paths: list[str | Path],
    attack_manifest_path: str | Path,
    *,
    results_dir: str | Path | None = None,
    weights: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Return ensemble rows combining member logits over the same attacks.

    Every member is verified against the attack manifest exactly as in
    :func:`build_metrics_records`; any member problem invalidates the whole
    ensemble instead of publishing rows from the surviving members. The
    bootstrap/trivial-baseline seed is the first member's seed.
    """

    if len(member_manifest_paths) < 2:
        raise ValueError("Un ensemble requiere al menos dos runs")

    attack_path = Path(attack_manifest_path)
    attacks = read_json_object(attack_path, code="missing_attack_manifest")
    verify_attack_manifest(attacks, attack_path)

    members = [_read_member(Path(path), attacks) for path in member_manifest_paths]
    exp_ids = [str(member.manifest["exp_id"]) for member in members]
    if len(set(exp_ids)) != len(exp_ids):
        raise ValueError("Los runs del ensemble no pueden repetirse")
    ensemble_id = "ENSEMBLE-" + "-".join(exp_ids)
    cache_dir = Path(results_dir) if results_dir is not None else attack_path.parent.parent
    common: dict[str, Any] = {
        "schema_version": METRICS_SCHEMA_VERSION,
        "model": "Ensemble",
        "run_manifest": None,
        "member_run_manifests": [str(member.run_path) for member in members],
        "attack_manifest": str(attack_path),
        "weights_sha256": None,
        "generator_model_hash": attacks.get("model_hash"),
        "source_exp_id": attacks.get("source_exp_id"),
        "adaptation": None,
    }
    pseudo_manifest = {"exp_id": ensemble_id}

    problems = [
        f"{member.manifest['exp_id']}:{problem}"
        for member in members
        for problem in member.problems
    ]
    if problems:
        return _invalid_records(
            pseudo_manifest,
            attacks,
            common=common,
            reason=";".join(problems),
        )

    models: list[nn.Module] = []
    for member in members:
        try:
            models.append(_load_member_model(member))
        except ProvenanceError as exc:
            return _invalid_records(
                pseudo_manifest,
                attacks,
                common=common,
                reason=f"{member.manifest['exp_id']}:{exc.code}",
            )

    evaluations = evaluate_ensemble_on_c0_attacks(
        models,
        attack_path,
        results_dir=cache_dir,
        device=_member_device(members[0]),
        weights=weights,
    )
    return _records_from_evaluations(
        evaluations,
        exp_id=ensemble_id,
        seed=int(members[0].manifest["seed"]),
        common=common,
    )


@dataclass(frozen=True)
class _Member:
    """One verified-against-attacks run manifest and its provenance problems."""

    manifest: dict[str, Any]
    run_path: Path
    weights_path: Path
    current_weights: str | None
    is_c1: bool
    source_exp_id: str | None
    source_hash: str | None
    problems: tuple[str, ...]


def _read_member(run_path: Path, attacks: dict[str, Any]) -> _Member:
    manifest = read_json_object(run_path, code="missing_run_manifest")
    verify_run_manifest(manifest, run_path)

    weights_path = Path(manifest["weights"]["path"])
    current_weights = sha256_path(weights_path)
    recorded_weights = manifest["weights"].get("sha256")
    is_c1 = is_c1_checkpoint(weights_path)
    source_exp_id, source_hash, source_problem = _source_model_hash(
        manifest,
        run_path,
        recorded_weights=recorded_weights,
        is_c1=is_c1,
    )

    problems: list[str] = []
    if current_weights is None or current_weights != recorded_weights:
        problems.append("weights_changed")
    if source_problem is not None:
        problems.append(source_problem)
    if attacks.get("source_exp_id") != source_exp_id:
        problems.append("attack_source_mismatch")
    expected_split = _expected_split_hash(manifest)
    if expected_split is None:
        problems.append("missing_split_hash")
    elif attacks.get("split_hash") != expected_split:
        problems.append("attack_split_mismatch")
    if attacks.get("model_hash") != source_hash:
        problems.append("attack_generator_mismatch")

    return _Member(
        manifest=manifest,
        run_path=run_path,
        weights_path=weights_path,
        current_weights=current_weights,
        is_c1=is_c1,
        source_exp_id=source_exp_id,
        source_hash=source_hash,
        problems=tuple(problems),
    )


def _member_common(member: _Member, attack_path: Path, attacks: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": METRICS_SCHEMA_VERSION,
        "model": "C1" if member.is_c1 else "C0",
        "run_manifest": str(member.run_path),
        "member_run_manifests": [str(member.run_path)],
        "attack_manifest": str(attack_path),
        "weights_sha256": member.current_weights,
        "generator_model_hash": attacks.get("model_hash"),
        "source_exp_id": attacks.get("source_exp_id"),
        "adaptation": None,
    }


def _member_device(member: _Member) -> str:
    return str(member.manifest["config"].get("training", {}).get("device", "auto"))


def _load_member_model(member: _Member) -> nn.Module:
    return _load_model(
        member.manifest,
        member.weights_path,
        is_c1=member.is_c1,
        source_exp_id=member.source_exp_id,
        source_weights_sha256=member.source_hash,
    )


def write_metrics_records(
    records: list[dict[str, Any]],
    metrics_dir: str | Path,
) -> list[Path]:
    """Write each record once under ``results/metrics/{exp_id}.json``."""

    if not records:
        raise ValueError("No hay métricas para escribir")
    directory = Path(metrics_dir)
    paths = []
    for record in records:
        exp_id = record.get("exp_id")
        if not isinstance(exp_id, str) or not exp_id:
            raise ValueError("Cada métrica necesita un exp_id")
        paths.append(write_once_json(directory / f"{exp_id}.json", record))
    return paths


def metric_id(model_exp_id: str, attack: str, epsilon: float, iterations: int) -> str:
    """Return a stable, filesystem-safe id for one model/attack row."""

    return f"{model_exp_id}-{attack.upper()}-e{epsilon:g}-i{iterations}"


def _auprc_or_none(logits: torch.Tensor, labels: torch.Tensor) -> float | None:
    """Return AUPRC, or ``None`` when a single class makes it undefined."""

    if labels.unique().numel() < 2:
        return None
    return compute_auprc(logits, labels)


def _attack_coverage(evaluation: Any) -> dict[str, float | int]:
    """Measure how much of the split the attack actually touched.

    Under the single-base token space (ADR-0010/0024) many examples admit no
    substitution, so an epsilon that changes nothing must not be read as
    robustness: the coverage makes the untouched fraction explicit.
    """

    changed = evaluation.adv_input_ids != evaluation.clean_input_ids
    changed &= evaluation.attention_mask.bool()
    changed_examples = int(changed.any(dim=1).sum().item())
    n_examples = int(evaluation.labels.numel())
    return {
        "n_examples": n_examples,
        "n_changed_examples": changed_examples,
        "n_changed_tokens": int(changed.sum().item()),
        "fraction_changed_examples": changed_examples / n_examples if n_examples else 0.0,
    }


def _records_from_evaluations(
    evaluations: list[AttackEvaluation],
    *,
    exp_id: str,
    seed: int,
    common: dict[str, Any],
) -> list[dict[str, Any]]:
    if not evaluations:
        raise ValueError("El manifiesto de ataques no produjo evaluaciones")
    labels = evaluations[0].labels
    clean_logits = evaluations[0].clean_logits
    clean_auc = compute_clean_auc(clean_logits, labels)
    clean_auprc = _auprc_or_none(clean_logits, labels)
    clean_correct_mask = clean_logits.argmax(dim=-1) == labels
    n_positive = int((labels == 1).sum().item())
    n_clean_correct_positive = int((clean_correct_mask & (labels == 1)).sum().item())
    n_clean_correct_negative = int((clean_correct_mask & (labels == 0)).sum().item())
    baseline = compute_trivial_baseline(labels, seed=seed)
    n_clean_correct = int((clean_logits.argmax(dim=-1) == labels).sum().item())
    quality = evaluate_quality_gate(
        clean_auc,
        n_clean_correct,
        random_auc=float(baseline["random_auc"]),
    )
    valid = True

    clean_record = {
        **common,
        **_ensemble_fields(None),
        **_adaptation_fields(None),
        "exp_id": exp_id,
        "attack": "None",
        # A clean row belongs to the model run, not to one attack manifest.
        "attack_manifest": None,
        "epsilon": 0.0,
        "iterations": 0,
        "clean_auc": clean_auc,
        "adv_auc": clean_auc,
        "clean_auprc": clean_auprc,
        "adv_auprc": clean_auprc,
        "asr": 0.0,
        "delta_auc": 0.0,
        "n_clean_correct": n_clean_correct,
        "n_positive": n_positive,
        "n_clean_correct_positive": n_clean_correct_positive,
        "n_clean_correct_negative": n_clean_correct_negative,
        "n_total": int(labels.numel()),
        "attack_coverage": None,
        "baseline": baseline,
        "sanity_margin": quality.margin,
        "sanity_threshold": quality.threshold,
        "sanity_passed": quality.passed,
        "uncertainty": None,
        "valid": valid,
        "status": "Completado" if valid else "Pendiente",
    }
    records = [clean_record]

    for evaluation in evaluations:
        metrics = compute_attack_metrics(
            clean_logits,
            evaluation.adv_logits,
            labels,
        )
        uncertainty = bootstrap_attack_intervals(
            clean_logits,
            evaluation.adv_logits,
            labels,
            seed=seed,
            groups=evaluation.groups,
        )
        row_valid = metrics.n_clean_correct > 0
        records.append(
            {
                **common,
                **_ensemble_fields(evaluation),
                **_adaptation_fields(evaluation),
                "exp_id": metric_id(
                    exp_id,
                    evaluation.attack,
                    evaluation.epsilon,
                    evaluation.iterations,
                ),
                "attack": evaluation.attack.upper(),
                "epsilon": evaluation.epsilon,
                "iterations": evaluation.iterations,
                "clean_auc": metrics.clean_auc,
                "adv_auc": metrics.adv_auc,
                "clean_auprc": clean_auprc,
                "adv_auprc": _auprc_or_none(evaluation.adv_logits, labels),
                "asr": metrics.asr if row_valid else None,
                "delta_auc": metrics.delta_auc if row_valid else None,
                "n_clean_correct": metrics.n_clean_correct,
                "n_positive": n_positive,
                "n_clean_correct_positive": n_clean_correct_positive,
                "n_clean_correct_negative": n_clean_correct_negative,
                "n_total": metrics.n_total,
                "attack_coverage": _attack_coverage(evaluation),
                "baseline": baseline,
                "sanity_margin": quality.margin,
                "sanity_threshold": quality.threshold,
                "sanity_passed": quality.passed,
                "uncertainty": uncertainty.to_dict() if row_valid else None,
                "valid": row_valid,
                "status": "Completado" if row_valid else "Pendiente",
            }
        )
    return records


def _adaptation_fields(evaluation: AttackEvaluation | None) -> dict[str, float | None]:
    """TTA/OOD diagnostics, or explicit ``None`` for non-adapted rows."""

    if not isinstance(evaluation, AdaptedAttackEvaluation):
        return {
            "ood_fraction_clean": None,
            "ood_fraction_adv": None,
            "activated_fraction_clean": None,
            "activated_fraction_adv": None,
            "mean_temperature_clean": None,
            "mean_temperature_adv": None,
        }
    return {
        "ood_fraction_clean": evaluation.ood_fraction_clean,
        "ood_fraction_adv": evaluation.ood_fraction_adv,
        "activated_fraction_clean": evaluation.activated_fraction_clean,
        "activated_fraction_adv": evaluation.activated_fraction_adv,
        "mean_temperature_clean": evaluation.mean_temperature_clean,
        "mean_temperature_adv": evaluation.mean_temperature_adv,
    }


def _ensemble_fields(evaluation: AttackEvaluation | None) -> dict[str, float | None]:
    """Ensemble diagnostics, or explicit ``None`` for single-model rows."""

    if not isinstance(evaluation, EnsembleAttackEvaluation):
        return {
            "agreement_clean": None,
            "agreement_adv": None,
            "mean_std_probabilities_clean": None,
            "mean_std_probabilities_adv": None,
        }
    return {
        "agreement_clean": evaluation.agreement_clean,
        "agreement_adv": evaluation.agreement_adv,
        "mean_std_probabilities_clean": evaluation.mean_std_probabilities_clean,
        "mean_std_probabilities_adv": evaluation.mean_std_probabilities_adv,
    }


def _invalid_records(
    manifest: dict[str, Any],
    attacks: dict[str, Any],
    *,
    common: dict[str, Any],
    reason: str,
) -> list[dict[str, Any]]:
    base = {
        **common,
        **_ensemble_fields(None),
        **_adaptation_fields(None),
        "clean_auc": None,
        "adv_auc": None,
        "clean_auprc": None,
        "adv_auprc": None,
        "asr": None,
        "delta_auc": None,
        "n_clean_correct": None,
        "n_positive": None,
        "n_clean_correct_positive": None,
        "n_clean_correct_negative": None,
        "n_total": None,
        "attack_coverage": None,
        "baseline": None,
        "sanity_margin": None,
        "sanity_threshold": None,
        "sanity_passed": False,
        "uncertainty": None,
        "valid": False,
        "status": "Pendiente",
        "reason": reason,
    }
    records = [
        {
            **base,
            "exp_id": manifest["exp_id"],
            "attack": "None",
            "attack_manifest": None,
            "epsilon": 0.0,
            "iterations": 0,
        }
    ]
    for run in attacks["runs"]:
        records.append(
            {
                **base,
                "exp_id": metric_id(
                    manifest["exp_id"],
                    str(run["attack"]),
                    float(run["epsilon"]),
                    int(run["iterations"]),
                ),
                "attack": str(run["attack"]).upper(),
                "epsilon": float(run["epsilon"]),
                "iterations": int(run["iterations"]),
            }
        )
    return records


def _source_model_hash(
    manifest: dict[str, Any],
    run_path: Path,
    *,
    recorded_weights: str | None,
    is_c1: bool,
) -> tuple[str | None, str | None, str | None]:
    if not is_c1:
        if not is_sha256(recorded_weights):
            return manifest["exp_id"], None, "missing_source_weights"
        return manifest["exp_id"], recorded_weights, None

    source_exp_id = manifest.get("training", {}).get("source_exp_id")
    if not isinstance(source_exp_id, str) or not source_exp_id:
        return None, None, "missing_source_exp_id"
    source_manifest = run_path.parent.parent / source_exp_id / "run_manifest.json"
    if not source_manifest.exists():
        return source_exp_id, None, "missing_source_manifest"
    try:
        source = read_json_object(source_manifest, code="invalid_source_manifest")
        verify_run_manifest(source, source_manifest)
    except ProvenanceError:
        return source_exp_id, None, "invalid_source_manifest"
    source_hash = source.get("weights", {}).get("sha256")
    if not is_sha256(source_hash):
        return source_exp_id, None, "missing_source_weights"
    return source_exp_id, source_hash, None


def _expected_split_hash(manifest: dict[str, Any]) -> str | None:
    data = manifest.get("data")
    if not isinstance(data, dict):
        return None
    splits = data.get("split_sha256")
    if not isinstance(splits, dict):
        return None
    value = splits.get("test")
    return value if isinstance(value, str) and value else None


def _load_model(
    manifest: dict[str, Any],
    weights_path: Path,
    *,
    is_c1: bool,
    source_exp_id: str | None,
    source_weights_sha256: str | None,
) -> nn.Module:
    model_payload = manifest.get("config", {}).get("model")
    if not isinstance(model_payload, dict):
        raise ValueError("El run manifest no declara config.model")
    model_cfg = model_config_from_payload(model_payload)
    if is_c1:
        return load_c1(
            model_cfg,
            weights_path,
            expected_source_exp_id=source_exp_id,
            expected_source_weights_sha256=source_weights_sha256,
        )
    return load_c0(model_cfg, weights_path)


__all__ = [
    "build_adapted_metrics_records",
    "build_ensemble_metrics_records",
    "build_metrics_records",
    "metric_id",
    "write_metrics_records",
]
