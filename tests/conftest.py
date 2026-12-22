"""Pytest configuration: headless rendering and shared real-model fixtures.

The suite always exercises the real pinned DNABERT-2 checkpoint; only the
data is synthetic. The tokenizer is stateless and loaded once per session,
while every test that needs a classifier builds a fresh instance (about
0.2 s from the local cache) so no test can leak weights into another.
"""

from __future__ import annotations

import gc
import os

os.environ.setdefault("MPLBACKEND", "Agg")
# The suite is CPU-only by contract: it must behave like CI (no GPU runner)
# and never compete for the small local GPU. An explicit CUDA_VISIBLE_DEVICES
# from the caller still wins.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from darwin_ann.config import ModelConfig
from darwin_ann.model import build_c0
from darwin_ann.tokenization import build_tokenizer, token_space_for


@pytest.fixture(autouse=True)
def _release_model_memory():
    """Collect each real model as soon as its test ends.

    A 117 M-parameter checkpoint plus masks and optimizer state is large, so
    waiting for the cyclic collector to reclaim it would stack several models
    in memory.
    """

    yield
    gc.collect()


@pytest.fixture(scope="session")
def model_config() -> ModelConfig:
    """The pinned real model configuration shared by the suite."""

    return ModelConfig()


@pytest.fixture(scope="session")
def real_tokenizer(model_config: ModelConfig):
    """The pinned DNABERT-2 tokenizer, loaded from the local cache only."""

    return build_tokenizer(model_config, local_files_only=True)


@pytest.fixture(scope="session")
def real_token_space(real_tokenizer, model_config: ModelConfig):
    """The attack token space of the real tokenizer."""

    return token_space_for(
        real_tokenizer,
        model_id=model_config.model_id,
        revision=model_config.revision,
    )


@pytest.fixture
def real_model(model_config: ModelConfig):
    """A fresh real C0 classifier in evaluation mode.

    The classifier head is newly initialized on every build, so the seed is
    fixed here to keep per-test predictions reproducible.
    """

    torch.manual_seed(0)
    model = build_c0(model_config)
    model.eval()
    return model
