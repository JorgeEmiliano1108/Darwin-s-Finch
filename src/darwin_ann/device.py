"""Device resolution and batch movement shared by model, training and attacks."""

from __future__ import annotations

from typing import Any

import torch


def resolve_device(device: str) -> torch.device:
    """Resolve ``"auto"``, ``"cpu"`` or ``"cuda"`` and fail on missing CUDA."""

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' pero CUDA no está disponible")
    return resolved


def batch_to_device(
    batch: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Move the three supervised tensors of a batch to ``device``."""

    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)
    return input_ids, attention_mask, labels
