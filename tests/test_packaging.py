"""Contract tests for the reproducible dependency set (ADR-0013)."""

from __future__ import annotations

import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_declares_pinned_runtime_dependencies() -> None:
    payload = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = payload["project"]["dependencies"]

    assert any(item.startswith("torch==") for item in dependencies)
    assert all("==" in item for item in dependencies)
    dead = ("mlflow", "accelerate", "peft", "scipy", "datasets")
    assert not any(item.startswith(dead) for item in dependencies)


def test_uv_lock_exists_and_is_hashed_export() -> None:
    lock = (PROJECT_ROOT / "requirements.lock").read_text(encoding="utf-8")

    assert "torch==" in lock
    assert "pytest==" in lock
    assert "--hash=sha256:" in lock
    assert "--no-hashes" not in lock
    assert (PROJECT_ROOT / "uv.lock").exists()


def test_lock_covers_every_pinned_requirement() -> None:
    lines = (PROJECT_ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines()

    for index, line in enumerate(lines):
        if "==" not in line or line.lstrip().startswith("#"):
            continue
        if not line.endswith("\\"):
            continue
        assert "--hash=sha256:" in lines[index + 1], f"{line!r} no declara hash"
