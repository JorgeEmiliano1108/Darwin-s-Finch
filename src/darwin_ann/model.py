"""C0 model construction and fine-tuning for DNABERT-2."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import platform
import random
import shutil
import subprocess
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

_GENOARMORY_SOURCE = "vendored:efa462d93fda6cd8b473dd830ac50d969831662d"


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for the C0 classifier."""

    model_id: str = "zhihan1996/DNABERT-2-117M"
    revision: str | None = "7bce263b15377fc15361f52cfab88f8b586abda0"
    num_labels: int = 2
    dropout: float = 0.1
    freeze_embeddings: bool = False
    use_mock: bool = False
    mock_vocab_size: int = 32
    mock_hidden_size: int = 16

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ValueError("model_id no puede estar vacío")
        if self.num_labels < 2:
            raise ValueError("num_labels debe ser al menos 2")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout debe estar en [0, 1)")
        if self.mock_vocab_size <= 4:
            raise ValueError("mock_vocab_size debe ser mayor que 4")
        if self.mock_hidden_size <= 0:
            raise ValueError("mock_hidden_size debe ser mayor que 0")

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelConfig:
        """Load the ``model`` section of a YAML config."""

        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(payload, dict):
            raise TypeError(f"El YAML {path} debe contener un mapeo")

        model = payload.get("model", payload)
        if not isinstance(model, dict):
            raise TypeError(f"La sección 'model' de {path} debe ser un mapeo")

        allowed = {field.name for field in fields(cls)}
        unknown = set(model) - allowed
        if unknown:
            raise ValueError(f"Claves desconocidas en {path}: {sorted(unknown)}")

        return cls(**model)


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for the C0 fine-tuning loop."""

    output_dir: Path = Path("models/c0")
    run_id: str = "c0"
    lr: float = 3e-5
    weight_decay: float = 0.01
    batch_size: int = 32
    optimizer: str = "adamw"
    epochs: int = 5
    patience: int = 2
    min_delta: float = 0.0
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    use_amp: bool = True
    seed: int = 42
    device: str = "auto"
    overwrite: bool = False
    tokenizer_dir: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        if self.tokenizer_dir is not None:
            object.__setattr__(self, "tokenizer_dir", Path(self.tokenizer_dir))

        if not self.run_id:
            raise ValueError("run_id no puede estar vacío")
        if self.lr < 0:
            raise ValueError("lr debe ser mayor o igual que 0")
        if self.weight_decay < 0:
            raise ValueError("weight_decay debe ser mayor o igual que 0")
        if self.batch_size <= 0:
            raise ValueError("batch_size debe ser mayor que 0")
        if self.optimizer != "adamw":
            raise ValueError("optimizer debe ser 'adamw'")
        if self.epochs < 1:
            raise ValueError("epochs debe ser al menos 1")
        if self.patience < 1:
            raise ValueError("patience debe ser al menos 1")
        if self.min_delta < 0:
            raise ValueError("min_delta debe ser mayor o igual que 0")
        if not 0.0 <= self.warmup_ratio <= 1.0:
            raise ValueError("warmup_ratio debe estar en [0, 1]")
        if self.grad_clip <= 0:
            raise ValueError("grad_clip debe ser mayor que 0")
        if self.seed < 0:
            raise ValueError("seed debe ser mayor o igual que 0")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device debe ser 'auto', 'cpu' o 'cuda'")

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        """Load the ``training`` section of a YAML config."""

        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(payload, dict):
            raise TypeError(f"El YAML {path} debe contener un mapeo")

        training = payload.get("training", payload)
        if not isinstance(training, dict):
            raise TypeError(f"La sección 'training' de {path} debe ser un mapeo")

        allowed = {field.name for field in fields(cls)}
        unknown = set(training) - allowed
        if unknown:
            raise ValueError(f"Claves desconocidas en {path}: {sorted(unknown)}")

        return cls(**training)


class _MockDNABERT(nn.Module):
    """Small local stand-in with the HuggingFace classifier interface.

    It deliberately has no network dependency so the unit tests run in
    milliseconds. It exposes ``config.num_labels`` and ``classifier`` just like
    a HuggingFace sequence-classification model.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_labels: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_labels=num_labels,
            hidden_dropout_prob=dropout,
            classifier_dropout=dropout,
            model_type="mock-dnabert",
        )
        self.embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.encoder = nn.Linear(hidden_size, hidden_size)
        self.activation = nn.Tanh()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        hidden = self.embedding(input_ids)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            hidden = hidden * mask
        hidden = self.activation(self.encoder(hidden))
        hidden = self.dropout(hidden)
        if attention_mask is None:
            pooled = hidden.mean(dim=1)
        else:
            denominator = attention_mask.sum(dim=1, keepdim=True).clamp(min=1)
            pooled = (hidden * attention_mask.unsqueeze(-1)).sum(dim=1) / denominator
        logits = self.classifier(pooled)
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return SimpleNamespace(loss=loss, logits=logits)

    def save_pretrained(self, save_directory: str | Path, **_: Any) -> None:
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / "pytorch_model.bin")
        (directory / "config.json").write_text(
            json.dumps(vars(self.config), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def build_c0(cfg: ModelConfig) -> nn.Module:
    """Build the C0 binary classifier.

    ``cfg.use_mock=True`` returns a tiny local model and never touches the
    network. The production path loads DNABERT-2 with a pinned revision.
    """

    if cfg.use_mock:
        return _MockDNABERT(
            vocab_size=cfg.mock_vocab_size,
            hidden_size=cfg.mock_hidden_size,
            num_labels=cfg.num_labels,
            dropout=cfg.dropout,
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_id,
        num_labels=cfg.num_labels,
        trust_remote_code=True,
        revision=cfg.revision,
        ignore_mismatched_sizes=False,
    )

    model.config.hidden_dropout_prob = cfg.dropout
    if hasattr(model.config, "classifier_dropout"):
        model.config.classifier_dropout = cfg.dropout

    if cfg.freeze_embeddings:
        for name, parameter in model.named_parameters():
            if "embedding" in name:
                parameter.requires_grad = False

    return model


def finetune_c0(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
) -> Path:
    """Fine-tune C0 with early stopping on validation AUC.

    Returns the run directory containing the best checkpoint, resolved config,
    training history and run manifest.
    """

    if len(train_loader) == 0:
        raise ValueError("train_loader no contiene batches")

    _set_seed(cfg.seed)
    device = _resolve_device(cfg.device)
    run_dir = Path(cfg.output_dir) / cfg.run_id
    if run_dir.exists():
        if not cfg.overwrite:
            raise FileExistsError(
                f"El run ya existe: {run_dir}. Usa otro run_id u overwrite=True."
            )
        shutil.rmtree(run_dir)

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
        val_auc, val_loss = _evaluate(model, val_loader, device)

        improved = math.isfinite(val_auc) and val_auc > best_val_auc + cfg.min_delta
        if improved:
            best_val_auc = val_auc
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_auc": float(val_auc),
                "best_val_auc": float(best_val_auc)
                if math.isfinite(best_val_auc)
                else None,
                "improved": improved,
            }
        )

        if epochs_without_improvement >= cfg.patience:
            stopped_early = True
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_val_auc = float(history[-1]["val_auc"]) if history else 0.0

    history_payload = {
        "epochs_requested": cfg.epochs,
        "epochs_run": len(history),
        "stopped_early": stopped_early,
        "best_val_auc": float(best_val_auc),
        "history": history,
    }

    _save_checkpoint(
        model=model,
        run_dir=run_dir,
        cfg=cfg,
        device=device,
        history_payload=history_payload,
        use_amp=use_amp,
    )
    return run_dir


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
        input_ids, attention_mask, labels = _batch_to_device(batch, device)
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


def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    logits_parts: list[torch.Tensor] = []
    label_parts: list[torch.Tensor] = []
    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():
        for batch in loader:
            input_ids, attention_mask, labels = _batch_to_device(batch, device)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            if loss is None:
                loss = F.cross_entropy(outputs.logits, labels)

            logits_parts.append(outputs.logits.detach().cpu())
            label_parts.append(labels.detach().cpu())
            batch_size = int(labels.size(0))
            total_loss += float(loss.detach().item()) * batch_size
            total_examples += batch_size

    if not logits_parts:
        return 0.0, 0.0

    logits = torch.cat(logits_parts, dim=0)
    labels = torch.cat(label_parts, dim=0)
    probabilities = torch.softmax(logits, dim=-1)[:, 1].float().numpy()
    try:
        val_auc = float(roc_auc_score(labels.numpy(), probabilities))
    except ValueError:
        val_auc = 0.0

    return val_auc, total_loss / max(total_examples, 1)


def _batch_to_device(
    batch: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)
    return input_ids, attention_mask, labels


def _autocast(use_amp: bool, amp_dtype: torch.dtype) -> Any:
    if not use_amp:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=amp_dtype)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' pero CUDA no está disponible")
    return resolved


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _save_checkpoint(
    *,
    model: nn.Module,
    run_dir: Path,
    cfg: TrainConfig,
    device: torch.device,
    history_payload: dict[str, Any],
    use_amp: bool,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)

    if hasattr(model, "save_pretrained"):
        try:
            model.save_pretrained(run_dir, safe_serialization=False)
        except TypeError:
            model.save_pretrained(run_dir)
    else:
        torch.save(model.state_dict(), run_dir / "pytorch_model.bin")

    if not (run_dir / "pytorch_model.bin").exists():
        torch.save(model.state_dict(), run_dir / "pytorch_model.bin")

    model_config = _config_to_dict(model.config)
    (run_dir / "config.json").write_text(
        json.dumps(model_config, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )

    (run_dir / "training_history.json").write_text(
        json.dumps(history_payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )

    resolved_config = {
        "training": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(cfg).items()
        },
        "model": model_config,
    }
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved_config, sort_keys=True),
        encoding="utf-8",
    )

    if cfg.tokenizer_dir is not None and cfg.tokenizer_dir.exists():
        shutil.copytree(
            cfg.tokenizer_dir,
            run_dir / "tokenizer",
            dirs_exist_ok=True,
        )

    manifest = {
        "run_id": cfg.run_id,
        "run_dir": str(run_dir),
        "model_id": getattr(model.config, "_name_or_path", None)
        or getattr(model.config, "model_type", None),
        "seed": cfg.seed,
        "device": str(device),
        "optimizer": cfg.optimizer,
        "lr": cfg.lr,
        "weight_decay": cfg.weight_decay,
        "batch_size": cfg.batch_size,
        "epochs_requested": history_payload["epochs_requested"],
        "epochs_run": history_payload["epochs_run"],
        "stopped_early": history_payload["stopped_early"],
        "best_val_auc": history_payload["best_val_auc"],
        "patience": cfg.patience,
        "min_delta": cfg.min_delta,
        "grad_clip": cfg.grad_clip,
        "use_amp": use_amp,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "git_sha": _git_sha(),
        "requirements_lock_sha256": _sha256_file(
            Path(__file__).resolve().parents[2] / "requirements.lock"
        ),
        "genoarmory_source": _GENOARMORY_SOURCE,
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _config_to_dict(config: Any) -> dict[str, Any]:
    if hasattr(config, "to_dict"):
        return dict(config.to_dict())
    if hasattr(config, "__dict__"):
        return dict(vars(config))
    return {"config": str(config)}


def _git_sha() -> str:
    repo_root = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
