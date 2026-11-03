"""Deterministic seeding helpers shared by data, training and attacks.

There is exactly one seed per experiment (ADR-0007). Derived streams use an
explicit ``offset`` or a worker seed, never an undocumented ``seed + n``.
"""

from __future__ import annotations

import random

import numpy as np
import torch


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed debe ser un entero")
    if seed < 0:
        raise ValueError("seed debe ser mayor o igual que 0")
    return seed


def set_global_seed(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy and torch, and make cuDNN deterministic."""

    seed = _validate_seed(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seeded_generator(seed: int, *, offset: int = 0) -> torch.Generator:
    """Return a torch generator for an explicit, reproducible seed stream."""

    seed = _validate_seed(seed)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset debe ser un entero >= 0")

    generator = torch.Generator()
    generator.manual_seed(seed + offset)
    return generator


def seed_worker(_worker_id: int) -> None:
    """``worker_init_fn`` that derives Python/NumPy seeds from torch."""

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
