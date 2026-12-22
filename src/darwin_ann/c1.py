"""C1 orchestration: build, persist and reload a pruned C0 (ADR-0001/0004).

The module owns the C1 checkpoint contract:

- ``models/c1/{exp_id}/pytorch_model.bin`` holds the wrapped weights.
- ``pruning_masks.pt`` and ``diversity_masks.pt`` hold the effective masks.
- ``plasticity.json`` records the source experiment, hashes and hyperparameters.

Loading goes through :mod:`darwin_ann.provenance`: the sidecar, both mask
hashes and the source identity are verified before any weights are loaded.
"""

from __future__ import annotations

import pickle
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from darwin_ann.artifacts import sha256_file, write_once_json, write_once_yaml
from darwin_ann.config import AppConfig, ModelConfig, PlasticityConfig, TrainConfig
from darwin_ann.evaluation import evaluate
from darwin_ann.model import build_c0
from darwin_ann.plasticity import C1Result, apply_homeostasis, build_c1, save_masks, wrap_with_masks
from darwin_ann.provenance import (
    C1_SCHEMA_VERSION,
    DIVERSITY_MASKS_NAME,
    PLASTICITY_NAME,
    PRUNING_MASKS_NAME,
    ProvenanceError,
    is_sha256,
    load_c1_sidecar,
)
from darwin_ann.runs import (
    build_run_manifest,
    run_dir,
    weights_dir,
    write_metrics,
    write_run_manifest,
)
from darwin_ann.training import finetune_c0, save_checkpoint


@dataclass(frozen=True)
class C1BuildResult:
    """A persisted C1 experiment and the paths needed to inspect it."""

    c1: C1Result
    run_directory: Path
    weights_directory: Path
    metrics: dict[str, Any]
    plasticity: dict[str, Any]


def build_c1_experiment(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    cfg: TrainConfig,
    plasticity: PlasticityConfig,
    *,
    app_config: AppConfig | None = None,
    data_info: dict[str, Any] | None = None,
    source_weights_sha256: str,
) -> C1BuildResult:
    """Prune, diversify and optionally recover C1, writing all provenance."""

    if plasticity.source_exp_id is None:
        raise ValueError("plasticity.source_exp_id es obligatorio para construir C1")
    if not is_sha256(source_weights_sha256):
        raise ValueError("source_weights_sha256 debe ser un SHA-256 hexadecimal")

    c1 = build_c1(model, plasticity, seed=cfg.seed)
    run_path = run_dir(cfg)
    checkpoint_path = weights_dir(cfg)

    if plasticity.recovery_epochs == 0:
        _prepare_empty_directories(run_path, checkpoint_path, cfg=cfg)
        save_checkpoint(c1.model, checkpoint_path, cfg)
        metadata = _write_c1_sidecars(
            checkpoint_path,
            c1,
            plasticity=plasticity,
            source_weights_sha256=source_weights_sha256,
        )
        metrics = evaluate(c1.model, test_loader, cfg.device)
        metrics_payload = {"split": "test", **metrics.to_dict()}
        _write_run_artifacts(
            run_path=run_path,
            checkpoint_path=checkpoint_path,
            model=c1.model,
            cfg=cfg,
            plasticity=plasticity,
            app_config=app_config,
            data_info=data_info or {},
            metrics=metrics_payload,
        )
        return C1BuildResult(
            c1=c1,
            run_directory=run_path,
            weights_directory=checkpoint_path,
            metrics=metrics_payload,
            plasticity=metadata,
        )

    recovery_cfg = replace(cfg, epochs=plasticity.recovery_epochs)
    metadata: dict[str, Any] = {}

    def _hook(checkpoint_dir: Path) -> None:
        metadata.update(
            _write_c1_sidecars(
                checkpoint_dir,
                c1,
                plasticity=plasticity,
                source_weights_sha256=source_weights_sha256,
            )
        )

    run_path = finetune_c0(
        c1.model,
        train_loader,
        val_loader,
        recovery_cfg,
        app_config=app_config,
        test_loader=test_loader,
        data_info=data_info,
        checkpoint_hook=_hook,
        training_extra={
            "recovery_epochs": plasticity.recovery_epochs,
            "source_exp_id": plasticity.source_exp_id,
        },
    )
    metrics = _read_json(run_path / "metrics.json")
    return C1BuildResult(
        c1=c1,
        run_directory=run_path,
        weights_directory=checkpoint_path,
        metrics=metrics,
        plasticity=metadata,
    )


def load_c1(
    cfg: ModelConfig,
    weights_path: str | Path,
    *,
    expected_source_exp_id: str | None = None,
    expected_source_weights_sha256: str | None = None,
) -> nn.Module:
    """Rebuild a C1 checkpoint only after verifying its full provenance."""

    path = Path(weights_path)
    if path.is_file():
        path = path.parent
    sidecar = load_c1_sidecar(
        path,
        expected_source_exp_id=expected_source_exp_id,
        expected_source_weights_sha256=expected_source_weights_sha256,
    )

    checkpoint = path / "pytorch_model.bin"
    if not checkpoint.exists():
        raise ProvenanceError("missing_c1_weights", f"Falta {checkpoint}")

    model = build_c0(cfg)
    model = wrap_with_masks(model, sidecar.masks)
    # Homeostasis hooks are not parameters: they register running-statistics
    # buffers that are part of the checkpoint, so they must exist before the
    # state dict is loaded (ADR-0026). A checkpoint written before the frozen
    # statistics existed fails closed instead of evaluating with batch stats.
    if sidecar.plasticity.get("homeostasis") is True:
        model = apply_homeostasis(
            model,
            coefficient=float(sidecar.plasticity["homeostasis_coefficient"]),
            target_mean=float(sidecar.plasticity.get("homeostasis_target_mean", 0.0)),
            target_variance=float(sidecar.plasticity.get("homeostasis_target_variance", 1.0)),
        ).model
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    except (OSError, pickle.UnpicklingError, RuntimeError, ValueError) as exc:
        raise ProvenanceError(
            "invalid_c1_weights", f"El checkpoint {checkpoint} no es válido: {exc}"
        ) from exc
    model.eval()
    return model


def _write_c1_sidecars(
    checkpoint_dir: Path,
    c1: C1Result,
    *,
    plasticity: PlasticityConfig,
    source_weights_sha256: str,
) -> dict[str, Any]:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    pruning_path = save_masks(checkpoint_dir / PRUNING_MASKS_NAME, c1.pruning_masks)
    diversity_path = save_masks(checkpoint_dir / DIVERSITY_MASKS_NAME, c1.diversity_masks)

    payload: dict[str, Any] = {
        "schema_version": C1_SCHEMA_VERSION,
        "source_exp_id": plasticity.source_exp_id,
        "source_weights_sha256": source_weights_sha256,
        "sparsity": c1.sparsity,
        "schedule": c1.schedule,
        "noise_std": c1.noise_std,
        "mask_ratio": c1.mask_ratio,
        "recovery_epochs": plasticity.recovery_epochs,
        "homeostasis": plasticity.homeostasis,
        "homeostasis_coefficient": plasticity.homeostasis_coefficient,
        "homeostasis_target_mean": plasticity.homeostasis_target_mean,
        "homeostasis_target_variance": plasticity.homeostasis_target_variance,
        "seed": c1.seed,
        "n_pruned": c1.n_pruned,
        "n_eligible": c1.n_eligible,
        "pruning_masks_sha256": sha256_file(pruning_path),
        "diversity_masks_sha256": sha256_file(diversity_path),
    }
    write_once_json(checkpoint_dir / PLASTICITY_NAME, payload)
    return payload


def _prepare_empty_directories(
    run_path: Path,
    checkpoint_path: Path,
    *,
    cfg: TrainConfig,
) -> None:
    for existing in (run_path, checkpoint_path):
        if existing.exists():
            if not cfg.overwrite:
                raise FileExistsError(
                    f"El run ya existe: {existing}. Usa otro exp_id u overwrite=True."
                )
            shutil.rmtree(existing)
    run_path.mkdir(parents=True, exist_ok=True)


def _write_run_artifacts(
    *,
    run_path: Path,
    checkpoint_path: Path,
    model: nn.Module,
    cfg: TrainConfig,
    plasticity: PlasticityConfig,
    app_config: AppConfig | None,
    data_info: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    resolved_config = _resolved_config(app_config, cfg, plasticity, model)
    write_once_yaml(run_path / "resolved_config.yaml", resolved_config)
    write_metrics(run_path, metrics)

    model_id, model_revision = _model_identity(model, app_config)
    manifest = build_run_manifest(
        exp_id=cfg.exp_id,
        model_id=model_id,
        model_revision=model_revision,
        seed=cfg.seed,
        config=resolved_config,
        data=data_info,
        training={
            "device": cfg.device,
            "optimizer": cfg.optimizer,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "epochs_requested": 0,
            "epochs_run": 0,
            "stopped_early": False,
            "patience": cfg.patience,
            "min_delta": cfg.min_delta,
            "grad_clip": cfg.grad_clip,
            "use_amp": False,
            "recovery_epochs": plasticity.recovery_epochs,
            "source_exp_id": plasticity.source_exp_id,
        },
        metrics=metrics,
        weights_path=checkpoint_path,
    )
    write_run_manifest(run_path, manifest)


def _resolved_config(
    app_config: AppConfig | None,
    cfg: TrainConfig,
    plasticity: PlasticityConfig,
    model: nn.Module,
) -> dict[str, Any]:
    if app_config is not None:
        return app_config.to_dict()
    return {
        "training": _jsonable(asdict(cfg)),
        "model": _config_to_dict(model.config),
        "plasticity": _jsonable(asdict(plasticity)),
        "exp_id": cfg.exp_id,
        "seed": cfg.seed,
    }


def _model_identity(
    model: nn.Module,
    app_config: AppConfig | None,
) -> tuple[str, str | None]:
    if app_config is not None:
        return app_config.model.model_id, app_config.model.revision
    config = model.config
    model_id = getattr(config, "_name_or_path", None) or getattr(config, "model_type", "unknown")
    return str(model_id), None


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _config_to_dict(config: Any) -> dict[str, Any]:
    if hasattr(config, "to_dict"):
        return dict(config.to_dict())
    if hasattr(config, "__dict__"):
        return dict(vars(config))
    return {"config": str(config)}


def _read_json(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))
