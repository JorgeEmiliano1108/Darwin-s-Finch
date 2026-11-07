"""Supervised fine-tuning loop and run-artifact writing for C0 and C1."""

from __future__ import annotations

import contextlib
import json
import math
import shutil
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from darwin_ann.artifacts import write_once_json, write_once_yaml
from darwin_ann.config import AppConfig, TrainConfig
from darwin_ann.device import batch_to_device, resolve_device
from darwin_ann.model import evaluate
from darwin_ann.reproducibility import set_global_seed
from darwin_ann.runs import (
    build_run_manifest,
    run_dir,
    weights_dir,
    write_metrics,
    write_run_manifest,
)


def finetune_c0(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
    *,
    app_config: AppConfig | None = None,
    test_loader: DataLoader | None = None,
    data_info: dict[str, Any] | None = None,
    checkpoint_hook: Callable[[Path], None] | None = None,
    training_extra: dict[str, Any] | None = None,
) -> Path:
    """Fine-tune a classifier with early stopping on validation AUC.

    Returns ``results/runs/{exp_id}``. Weights live under
    ``models/{model}/{exp_id}``; the manifest, metrics and history live under
    the returned run directory.
    """

    if len(train_loader) == 0:
        raise ValueError("train_loader no contiene batches")

    set_global_seed(cfg.seed)
    device = resolve_device(cfg.device)
    directory = run_dir(cfg)
    checkpoint_dir = weights_dir(cfg)

    for existing in (directory, checkpoint_dir):
        if existing.exists():
            if not cfg.overwrite:
                raise FileExistsError(
                    f"El run ya existe: {existing}. Usa otro exp_id u overwrite=True."
                )
            shutil.rmtree(existing)

    model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("El modelo no tiene parámetros entrenables")

    optimizer = torch.optim.AdamW(
        trainable,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    total_steps = max(1, len(train_loader) * cfg.epochs)
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    use_amp = cfg.use_amp and device.type == "cuda"
    amp_dtype = torch.float16
    if use_amp and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_val_auc = float("-inf")
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    stopped_early = False
    history: list[dict[str, Any]] = []

    for epoch in range(1, cfg.epochs + 1):
        train_loss = _train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            grad_clip=cfg.grad_clip,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        val_result = evaluate(model, val_loader, device)

        improved = math.isfinite(val_result.auc) and (val_result.auc > best_val_auc + cfg.min_delta)
        if improved:
            best_val_auc = val_result.auc
            best_val_loss = val_result.loss
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": val_result.loss,
                "val_auc": val_result.auc,
                "val_accuracy": val_result.accuracy,
                "best_val_auc": float(best_val_auc) if math.isfinite(best_val_auc) else None,
                "improved": improved,
            }
        )

        if epochs_without_improvement >= cfg.patience:
            stopped_early = True
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    elif history:
        best_val_auc = float(history[-1]["val_auc"])
        best_val_loss = float(history[-1]["val_loss"])

    history_payload = {
        "epochs_requested": cfg.epochs,
        "epochs_run": len(history),
        "stopped_early": stopped_early,
        "best_val_auc": float(best_val_auc),
        "best_val_loss": float(best_val_loss),
        "history": history,
    }

    evaluation_loader = test_loader if test_loader is not None else val_loader
    evaluation_split = "test" if test_loader is not None else "val"
    eval_result = evaluate(model, evaluation_loader, device)

    save_checkpoint(model, checkpoint_dir, cfg)
    if checkpoint_hook is not None:
        checkpoint_hook(checkpoint_dir)
    _write_run_artifacts(
        directory=directory,
        checkpoint_dir=checkpoint_dir,
        model=model,
        cfg=cfg,
        app_config=app_config,
        history_payload=history_payload,
        metrics_payload={
            "split": evaluation_split,
            **eval_result.to_dict(),
            "best_val_auc": float(best_val_auc),
            "best_val_loss": float(best_val_loss),
        },
        data_info=data_info or {},
        device=device,
        use_amp=use_amp,
        training_extra=training_extra,
    )
    return directory


def _train_one_epoch(
    *,
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    grad_clip: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0

    for batch in loader:
        input_ids, attention_mask, labels = batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        with _autocast(use_amp, amp_dtype):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            if loss is None:
                loss = F.cross_entropy(outputs.logits, labels)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        scheduler.step()
        batch_size = int(labels.size(0))
        total_loss += float(loss.detach().item()) * batch_size
        total_examples += batch_size

    return total_loss / max(total_examples, 1)


def _autocast(use_amp: bool, amp_dtype: torch.dtype) -> Any:
    if not use_amp:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=amp_dtype)


def save_checkpoint(model: nn.Module, checkpoint_dir: Path, cfg: TrainConfig) -> None:
    """Write model weights, config and tokenizer under ``checkpoint_dir``."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if hasattr(model, "save_pretrained"):
        try:
            model.save_pretrained(checkpoint_dir, safe_serialization=False)
        except TypeError:
            model.save_pretrained(checkpoint_dir)
    else:
        torch.save(model.state_dict(), checkpoint_dir / "pytorch_model.bin")

    if not (checkpoint_dir / "pytorch_model.bin").exists():
        torch.save(model.state_dict(), checkpoint_dir / "pytorch_model.bin")

    model_config = _config_to_dict(model.config)
    (checkpoint_dir / "config.json").write_text(
        json.dumps(model_config, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )

    if cfg.tokenizer_dir is not None and cfg.tokenizer_dir.exists():
        shutil.copytree(
            cfg.tokenizer_dir,
            checkpoint_dir / "tokenizer",
            dirs_exist_ok=True,
        )


def _write_run_artifacts(
    *,
    directory: Path,
    checkpoint_dir: Path,
    model: nn.Module,
    cfg: TrainConfig,
    app_config: AppConfig | None,
    history_payload: dict[str, Any],
    metrics_payload: dict[str, Any],
    data_info: dict[str, Any],
    device: torch.device,
    use_amp: bool,
    training_extra: dict[str, Any] | None = None,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    model_id, model_revision = _model_identity(model, app_config)
    resolved_config = (
        app_config.to_dict()
        if app_config is not None
        else {
            "training": _jsonable(asdict(cfg)),
            "model": _config_to_dict(model.config),
        }
    )

    write_once_yaml(directory / "resolved_config.yaml", resolved_config)
    write_once_json(directory / "training_history.json", history_payload)
    write_metrics(directory, metrics_payload)

    manifest = build_run_manifest(
        exp_id=cfg.exp_id,
        model_id=model_id,
        model_revision=model_revision,
        seed=cfg.seed,
        config=resolved_config,
        data=data_info,
        training={
            "device": str(device),
            "optimizer": cfg.optimizer,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "epochs_requested": history_payload["epochs_requested"],
            "epochs_run": history_payload["epochs_run"],
            "stopped_early": history_payload["stopped_early"],
            "best_val_auc": history_payload["best_val_auc"],
            "patience": cfg.patience,
            "min_delta": cfg.min_delta,
            "grad_clip": cfg.grad_clip,
            "use_amp": use_amp,
            **(training_extra or {}),
        },
        metrics=metrics_payload,
        weights_path=checkpoint_dir,
    )
    write_run_manifest(directory, manifest)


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
