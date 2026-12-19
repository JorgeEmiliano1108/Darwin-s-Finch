"""Pure evaluation helpers shared by the model and training layers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from darwin_ann.device import batch_to_device, resolve_device


@dataclass(frozen=True)
class EvalResult:
    """Evaluation metrics for one split."""

    loss: float
    auc: float
    accuracy: float
    n_examples: int
    positive_rate: float

    def __post_init__(self) -> None:
        if self.n_examples <= 0:
            raise ValueError("n_examples debe ser mayor que 0")
        if not 0.0 <= self.auc <= 1.0:
            raise ValueError("auc debe estar en [0, 1]")
        if not 0.0 <= self.accuracy <= 1.0:
            raise ValueError("accuracy debe estar en [0, 1]")
        if not 0.0 <= self.positive_rate <= 1.0:
            raise ValueError("positive_rate debe estar en [0, 1]")
        if not math.isfinite(self.loss) or self.loss < 0:
            raise ValueError("loss debe ser finita y no negativa")

    def to_dict(self) -> dict[str, float | int]:
        return {
            "loss": self.loss,
            "auc": self.auc,
            "accuracy": self.accuracy,
            "n_examples": self.n_examples,
            "positive_rate": self.positive_rate,
        }


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device = "auto",
) -> EvalResult:
    """Evaluate a model on one split.

    A split with a single class is an error: AUC is undefined, and silently
    reporting ``0.0`` would hide a broken split or a broken label pipeline.
    """

    resolved = resolve_device(device) if isinstance(device, str) else device
    model.to(resolved)
    model.eval()
    logits_parts: list[torch.Tensor] = []
    label_parts: list[torch.Tensor] = []
    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():
        for batch in loader:
            input_ids, attention_mask, labels = batch_to_device(batch, resolved)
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

    if total_examples == 0:
        raise ValueError("El split de evaluación está vacío")

    logits = torch.cat(logits_parts, dim=0)
    labels = torch.cat(label_parts, dim=0)
    probabilities = torch.softmax(logits, dim=-1)[:, 1].float().numpy()
    label_array = labels.numpy()

    unique_labels = np.unique(label_array)
    if unique_labels.size < 2:
        raise ValueError(
            "El split de evaluación contiene una sola clase "
            f"({unique_labels.tolist()}); no se puede calcular ROC-AUC"
        )

    predictions = logits.argmax(dim=-1).numpy()
    return EvalResult(
        loss=total_loss / total_examples,
        auc=float(roc_auc_score(label_array, probabilities)),
        accuracy=float((predictions == label_array).mean()),
        n_examples=total_examples,
        positive_rate=float(label_array.mean()),
    )
