"""Contract tests for deterministic seeding helpers."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from darwin_ann.reproducibility import (
    seed_worker,
    seeded_generator,
    set_global_seed,
)


def _draw() -> tuple[float, float, torch.Tensor]:
    return random.random(), float(np.random.rand()), torch.rand(3)


def test_set_global_seed_reproduces_every_stream() -> None:
    set_global_seed(11)
    first = _draw()
    set_global_seed(11)
    second = _draw()

    assert first[0] == second[0]
    assert first[1] == second[1]
    torch.testing.assert_close(first[2], second[2])


def test_different_seeds_produce_different_streams() -> None:
    set_global_seed(1)
    first = _draw()
    set_global_seed(2)
    second = _draw()

    assert first[0] != second[0]
    assert first[1] != second[1]


@pytest.mark.parametrize("seed", [-1, -100])
def test_negative_seed_is_rejected(seed: int) -> None:
    with pytest.raises(ValueError, match="seed"):
        set_global_seed(seed)


def test_non_integer_seed_is_rejected() -> None:
    with pytest.raises(TypeError, match="seed"):
        set_global_seed("42")  # type: ignore[arg-type]


def test_seeded_generator_is_reproducible_and_offset_changes_stream() -> None:
    first = torch.rand(5, generator=seeded_generator(3))
    second = torch.rand(5, generator=seeded_generator(3))
    other = torch.rand(5, generator=seeded_generator(3, offset=1))

    torch.testing.assert_close(first, second)
    assert not torch.equal(first, other)


def test_seeded_generator_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="seed"):
        seeded_generator(-1)
    with pytest.raises(ValueError, match="offset"):
        seeded_generator(1, offset=-1)


def test_seed_worker_derives_from_torch_initial_seed() -> None:
    torch.manual_seed(1234)
    seed_worker(0)
    first = (random.random(), float(np.random.rand()))

    torch.manual_seed(1234)
    seed_worker(7)
    second = (random.random(), float(np.random.rand()))

    assert first == second
