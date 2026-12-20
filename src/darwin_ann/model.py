"""C0 model construction, evaluation and fine-tuning for DNABERT-2."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification

from darwin_ann.config import AppConfig, ModelConfig, TrainConfig
from darwin_ann.device import resolve_device
from darwin_ann.evaluation import EvalResult, evaluate
from darwin_ann.tokenization import TokenSpace

__all__ = [
    "EvalResult",
    "build_c0",
    "evaluate",
    "extract_features",
    "finetune_c0",
    "load_c0",
    "predict_logits",
]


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

    def pooled_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.embedding(input_ids)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            hidden = hidden * mask
        hidden = self.activation(self.encoder(hidden))
        hidden = self.dropout(hidden)
        if attention_mask is None:
            return hidden.mean(dim=1)
        denominator = attention_mask.sum(dim=1, keepdim=True).clamp(min=1)
        return (hidden * attention_mask.unsqueeze(-1)).sum(dim=1) / denominator

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        pooled = self.pooled_features(input_ids, attention_mask)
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
    model.config.attention_probs_dropout_prob = cfg.dropout
    if hasattr(model.config, "classifier_dropout"):
        model.config.classifier_dropout = cfg.dropout
    _prefer_portable_attention(model, cfg.dropout)

    if cfg.freeze_embeddings:
        for name, parameter in model.named_parameters():
            if "embedding" in name:
                parameter.requires_grad = False

    return model


def _prefer_portable_attention(model: nn.Module, dropout: float) -> None:
    """Force DNABERT-2's portable PyTorch attention branch.

    The remote ``BertSelfAttention`` takes a Triton kernel whenever its
    ``p_dropout`` flag is zero. That kernel asserts CUDA tensors and produces
    device-dependent behaviour. Always selecting the PyTorch branch keeps CPU
    and GPU runs equivalent, at the cost of some throughput. The real dropout
    probability stays in ``module.dropout`` and is disabled by ``eval()`` as
    usual.
    """

    for module in model.modules():
        if hasattr(module, "p_dropout") and hasattr(module, "dropout"):
            module.p_dropout = dropout if dropout > 0 else 1e-12
            module.dropout.p = dropout


def load_c0(cfg: ModelConfig, weights_path: str | Path) -> nn.Module:
    """Load a fine-tuned C0 checkpoint for evaluation or attacks.

    ``weights_path`` may point at the checkpoint directory or at its
    ``pytorch_model.bin``. The returned model is in evaluation mode.
    """

    path = Path(weights_path)
    if path.is_file():
        path = path.parent
    if not path.exists():
        raise FileNotFoundError(f"No existe el checkpoint de C0: {path}")

    checkpoint = path / "pytorch_model.bin"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Falta {checkpoint}")

    # Build from the pinned model id, not from the checkpoint directory: the
    # DNABERT-2 checkpoint only stores weights/config, while its custom modeling
    # code lives in the HuggingFace cache and cannot be resolved from a local
    # `trust_remote_code=True` path.
    model = build_c0(cfg)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)

    model.eval()
    return model


def predict_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    device: str | torch.device = "auto",
    batch_size: int = 64,
) -> torch.Tensor:
    """Return logits for explicit token ids without changing the model state."""

    def _logits(ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return model(input_ids=ids, attention_mask=mask).logits

    parts = [
        _logits(ids, mask).detach().cpu()
        for ids, mask in _eval_batches(model, input_ids, attention_mask, device, batch_size)
    ]
    return torch.cat(parts, dim=0)


def extract_features(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    device: str | torch.device = "auto",
    batch_size: int = 64,
) -> torch.Tensor:
    """Return pooled features (N, D) for explicit token ids, without training.

    The pooled representation is the input of the classifier: the mock model
    exposes it as ``pooled_features`` and Hugging Face sequence classifiers
    expose it through their base model's pooler (or a masked mean of the last
    hidden state). Models with neither seam fail closed.
    """

    def _features(ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pooled = getattr(model, "pooled_features", None)
        if callable(pooled):
            return pooled(ids, mask)
        return _hf_pooled_features(model, ids, mask)

    parts = [
        _features(ids, mask).detach().cpu()
        for ids, mask in _eval_batches(model, input_ids, attention_mask, device, batch_size)
    ]
    return torch.cat(parts, dim=0)


def _hf_pooled_features(
    model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    base = next(
        (
            module
            for name in ("bert", "roberta", "base_model")
            if isinstance((module := getattr(model, name, None)), nn.Module)
        ),
        None,
    )
    if base is None:
        raise ValueError("El modelo no expone un seam de features para adaptación TTA/OOD")
    outputs = base(input_ids=input_ids, attention_mask=attention_mask)
    pooler = getattr(outputs, "pooler_output", None)
    if pooler is not None:
        return pooler
    if isinstance(outputs, (tuple, list)):
        # Some remote modeling code returns plain tuples
        # (last_hidden_state, pooled_output, ...) instead of ModelOutput.
        if len(outputs) >= 2 and torch.is_tensor(outputs[1]) and outputs[1].dim() == 2:
            return outputs[1]
        hidden = outputs[0]
    else:
        hidden = outputs.last_hidden_state
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    denominator = attention_mask.sum(dim=1, keepdim=True).clamp(min=1)
    return (hidden * mask).sum(dim=1) / denominator


def _eval_batches(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    device: str | torch.device,
    batch_size: int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield device batches under ``eval()``/``no_grad``, restoring mode after."""

    if input_ids.dim() != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError("input_ids y attention_mask deben tener forma (N, L)")
    if batch_size <= 0:
        raise ValueError("batch_size debe ser mayor que 0")

    resolved = resolve_device(device) if isinstance(device, str) else device
    model.to(resolved)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, input_ids.size(0), batch_size):
                stop = start + batch_size
                yield input_ids[start:stop].to(resolved), attention_mask[start:stop].to(resolved)
    finally:
        model.train(was_training)
    if input_ids.size(0) == 0:
        raise ValueError("No hay ejemplos para predecir")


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
    """Compatibility wrapper around :func:`darwin_ann.training.finetune_c0`."""

    from darwin_ann.training import finetune_c0 as _finetune_c0

    return _finetune_c0(
        model,
        train_loader,
        val_loader,
        cfg,
        app_config=app_config,
        test_loader=test_loader,
        data_info=data_info,
        checkpoint_hook=checkpoint_hook,
        training_extra=training_extra,
        token_space=token_space,
    )
