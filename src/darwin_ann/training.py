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
from darwin_ann.attack import adversarial_input_ids, free_adversarial_tokens
from darwin_ann.config import AppConfig, TrainConfig
from darwin_ann.device import batch_to_device, resolve_device
from darwin_ann.evaluation import evaluate
from darwin_ann.reproducibility import set_global_seed
from darwin_ann.runs import (
    build_run_manifest,
    run_dir,
    weights_dir,
    write_metrics,
    write_run_manifest,
)
from darwin_ann.tokenization import TokenSpace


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
    token_space: TokenSpace | None = None,
) -> Path:
    """Fine-tune a classifier with early stopping on validation AUC.

    Returns ``results/runs/{exp_id}``. Weights live under
    ``models/{model}/{exp_id}``; the manifest, metrics and history live under
    the returned run directory.
    """

    if len(train_loader) == 0:
        raise ValueError("train_loader no contiene batches")
    if cfg.adversarial and token_space is None:
        raise ValueError("token_space es obligatorio cuando adversarial=True")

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
    if cfg.sam and use_amp:
        raise ValueError("SAM no está soportado con AMP; usa use_amp: false")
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
            cfg=cfg,
            token_space=token_space,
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
    cfg: TrainConfig,
    token_space: TokenSpace | None,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0

    for batch in loader:
        input_ids, attention_mask, labels = batch_to_device(batch, device)
        variants = _adversarial_variants(
            model, input_ids, attention_mask, labels, cfg, token_space, device
        )
        model.train()

        optimizer.zero_grad(set_to_none=True)
        batch_loss = _accumulate_gradients(
            model,
            variants,
            input_ids,
            attention_mask,
            labels,
            cfg,
            scaler,
            use_amp,
            amp_dtype,
            device,
        )

        if cfg.sam:
            perturbation = _sam_perturb(model, cfg.sam_rho)
            optimizer.zero_grad(set_to_none=True)
            _accumulate_gradients(
                model,
                variants,
                input_ids,
                attention_mask,
                labels,
                cfg,
                scaler,
                use_amp,
                amp_dtype,
                device,
            )
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            _sam_restore(model, perturbation)
        elif scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        scheduler.step()
        batch_size = int(labels.size(0))
        total_loss += batch_loss * batch_size
        total_examples += batch_size

    return total_loss / max(total_examples, 1)


def _adversarial_variants(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    cfg: TrainConfig,
    token_space: TokenSpace | None,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Return the adversarial views used by one optimizer step."""

    if not cfg.adversarial:
        return (input_ids,)
    if token_space is None:
        raise ValueError("token_space es obligatorio cuando adversarial=True")
    if cfg.adv_attack == "freelb":
        return free_adversarial_tokens(
            model,
            input_ids,
            attention_mask,
            labels,
            token_space,
            epsilon=cfg.adv_epsilon,
            steps=cfg.adv_steps,
            seed=cfg.seed,
            device=device,
        )
    attack = "pgd" if cfg.adv_attack == "adfar" else cfg.adv_attack
    iterations = cfg.adv_iterations if attack == "pgd" else 1
    return (
        adversarial_input_ids(
            model,
            input_ids,
            attention_mask,
            labels,
            token_space,
            attack=attack,
            epsilon=cfg.adv_epsilon,
            iterations=iterations,
            device=device,
        ),
    )


def _accumulate_gradients(
    model: nn.Module,
    variants: tuple[torch.Tensor, ...],
    clean_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    cfg: TrainConfig,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
    amp_dtype: torch.dtype,
    device: torch.device,
) -> float:
    """Backprop the mean loss of every variant and return its value."""

    total = 0.0
    for adversarial in variants:
        adversarial = adversarial.to(device)
        with _autocast(use_amp, amp_dtype):
            loss = _variant_loss(model, adversarial, clean_ids, attention_mask, labels, cfg)
        scaled = loss / len(variants)
        if scaler is not None:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()
        total += float(loss.detach().item())
    return total / len(variants)


def _variant_loss(
    model: nn.Module,
    adversarial: torch.Tensor,
    clean_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    cfg: TrainConfig,
) -> torch.Tensor:
    outputs = model(input_ids=adversarial, attention_mask=attention_mask, labels=labels)
    loss = outputs.loss
    if loss is None:
        loss = F.cross_entropy(outputs.logits, labels)
    if cfg.adversarial and cfg.adv_attack == "adfar":
        clean_outputs = model(input_ids=clean_ids, attention_mask=attention_mask, labels=labels)
        clean_loss = clean_outputs.loss
        if clean_loss is None:
            clean_loss = F.cross_entropy(clean_outputs.logits, labels)
        loss = clean_loss + cfg.adv_beta * _feature_scatter(clean_outputs, outputs)
    return loss


def _feature_scatter(clean_outputs: Any, adversarial_outputs: Any) -> torch.Tensor:
    """Return one minus the mean cosine similarity between feature vectors."""

    clean = _representations(clean_outputs)
    adversarial = _representations(adversarial_outputs)
    return 1.0 - F.cosine_similarity(clean, adversarial, dim=-1).mean()


def _representations(outputs: Any) -> torch.Tensor:
    hidden = getattr(outputs, "hidden_states", None)
    if hidden is None:
        return outputs.logits
    last = hidden[-1] if isinstance(hidden, (tuple, list)) else hidden
    return last.mean(dim=1)


def _sam_perturb(model: nn.Module, rho: float) -> dict[str, torch.Tensor]:
    """Move the weights to the worst point of the current loss landscape."""

    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    if not gradients:
        return {}
    norm = torch.linalg.vector_norm(torch.stack([gradient.norm(2) for gradient in gradients]), 2)
    if not torch.isfinite(norm) or float(norm) == 0.0:
        return {}
    scale = rho / (float(norm) + 1e-12)
    perturbation: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                continue
            step = parameter.grad * scale
            perturbation[name] = step.detach().clone()
            parameter.add_(step)
    return perturbation


def _sam_restore(model: nn.Module, perturbation: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in perturbation:
                parameter.sub_(perturbation[name])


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
            "adversarial": cfg.adversarial,
            "adv_attack": cfg.adv_attack if cfg.adversarial else None,
            "adv_epsilon": cfg.adv_epsilon if cfg.adversarial else None,
            "adv_iterations": cfg.adv_iterations if cfg.adversarial else None,
            "adv_steps": cfg.adv_steps if cfg.adversarial else None,
            "adv_beta": cfg.adv_beta if cfg.adversarial else None,
            "sam": cfg.sam,
            "sam_rho": cfg.sam_rho if cfg.sam else None,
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
