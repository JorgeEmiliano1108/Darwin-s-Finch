"""Run layout and provenance manifests (ADR-0009).

A run has two homes:

- ``results/runs/{exp_id}/`` holds ``run_manifest.json``,
  ``resolved_config.yaml``, ``metrics.json`` and training history.
- ``models/{model}/{exp_id}/`` holds only weights and tokenizer files.

This module owns the layout and the manifest schema. It does not train, and it
does not know how the weights were produced.
"""

from __future__ import annotations

import platform
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from darwin_ann.artifacts import (
    sha256_file,
    sha256_json,
    write_once_json,
)
from darwin_ann.config import TrainConfig, validate_exp_id

SCHEMA_VERSION = 1
MANIFEST_NAME = "run_manifest.json"
METRICS_NAME = "metrics.json"
RESOLVED_CONFIG_NAME = "resolved_config.yaml"

_REQUIRED_STATUS = {"success", "failed"}


def find_project_file(name: str, *, start: str | Path | None = None) -> Path | None:
    """Search upwards for ``name`` starting at ``start`` (default: package dir).

    Returns the first match or ``None``. ``name`` may contain a relative path,
    for example ``"requirements.lock"`` or ``".git"``.
    """

    if not name:
        raise ValueError("name no puede estar vacío")

    current = Path(start) if start is not None else Path(__file__).resolve().parent
    current = current.resolve()
    if current.is_file():
        current = current.parent

    for directory in (current, *current.parents):
        candidate = directory / name
        if candidate.exists():
            return candidate
    return None


def _repo_root() -> Path | None:
    git_marker = find_project_file(".git")
    return git_marker.parent if git_marker is not None else None


def _run_git(*args: str) -> str | None:
    root = _repo_root()
    if root is None:
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def git_sha() -> str:
    """Return the current commit SHA, or ``"unknown"`` outside a repository."""

    return _run_git("rev-parse", "HEAD") or "unknown"


def git_dirty() -> bool | None:
    """Return whether the working tree has changes, or ``None`` if unknown."""

    status = _run_git("status", "--porcelain")
    if status is None:
        return None
    return bool(status)


def collect_environment() -> dict[str, Any]:
    """Collect reproducibility facts about the current machine and checkout."""

    lock = find_project_file("requirements.lock")
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "requirements_lock_sha256": sha256_file(lock) if lock is not None else None,
        "genoarmory_source": (
            "vendored:efa462d93fda6cd8b473dd830ac50d969831662d; "
            "not used by native attacks or metrics"
        ),
    }


def run_dir(cfg: TrainConfig) -> Path:
    """Return ``results/runs/{exp_id}`` for ``cfg``."""

    return Path(cfg.results_dir) / cfg.exp_id


def weights_dir(cfg: TrainConfig) -> Path:
    """Return ``models/{model}/{exp_id}`` for ``cfg``."""

    return Path(cfg.weights_dir) / cfg.exp_id


def sha256_path(path: str | Path) -> str | None:
    """Hash a file, or a directory as a sorted ``relative:hash`` listing."""

    target = Path(path)
    if not target.exists():
        return None
    if target.is_file():
        return sha256_file(target)

    entries: dict[str, str] = {}
    for item in sorted(target.rglob("*")):
        if item.is_file():
            entries[item.relative_to(target).as_posix()] = sha256_file(item)
    return sha256_json(entries)


def require_sha256_path(path: str | Path, *, label: str) -> str:
    """Return the hash of an existing artifact or fail with a domain message."""

    digest = sha256_path(path)
    if digest is None:
        raise FileNotFoundError(f"No existe {label}: {path}")
    return digest


@dataclass(frozen=True)
class RunManifest:
    """Everything needed to understand where a set of weights came from."""

    exp_id: str
    model_id: str
    seed: int
    config: dict[str, Any]
    environment: dict[str, Any] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    weights: dict[str, Any] = field(default_factory=dict)
    model_revision: str | None = None
    status: str = "success"
    created_at: str = ""
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "exp_id", validate_exp_id(self.exp_id))
        if not self.model_id:
            raise ValueError("model_id no puede estar vacío")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed debe ser un entero >= 0")
        if self.status not in _REQUIRED_STATUS:
            raise ValueError(f"status debe ser uno de {sorted(_REQUIRED_STATUS)}")
        for name in ("config", "environment", "data", "training", "metrics", "weights"):
            if not isinstance(getattr(self, name), dict):
                raise TypeError(f"{name} debe ser un mapeo")
        if not self.created_at:
            object.__setattr__(self, "created_at", datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly payload with no aliasing to the manifest."""

        return {
            "schema_version": self.schema_version,
            "exp_id": self.exp_id,
            "status": self.status,
            "created_at": self.created_at,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "seed": self.seed,
            "config": dict(self.config),
            "environment": dict(self.environment),
            "data": dict(self.data),
            "training": dict(self.training),
            "metrics": dict(self.metrics),
            "weights": dict(self.weights),
        }


def build_run_manifest(
    *,
    exp_id: str,
    model_id: str,
    seed: int,
    config: dict[str, Any],
    model_revision: str | None = None,
    data: dict[str, Any] | None = None,
    training: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    weights_path: str | Path | None = None,
    status: str = "success",
    environment: dict[str, Any] | None = None,
) -> RunManifest:
    """Build a manifest, filling environment and weights hashes when possible."""

    weights: dict[str, Any] = {}
    if weights_path is not None:
        weights = {
            "path": str(Path(weights_path)),
            "sha256": sha256_path(weights_path),
        }

    return RunManifest(
        exp_id=exp_id,
        model_id=model_id,
        model_revision=model_revision,
        seed=seed,
        config=dict(config),
        environment=collect_environment() if environment is None else dict(environment),
        data={} if data is None else dict(data),
        training={} if training is None else dict(training),
        metrics={} if metrics is None else dict(metrics),
        weights=weights,
        status=status,
    )


def write_run_manifest(
    directory: str | Path,
    manifest: RunManifest,
    *,
    force: bool = False,
) -> Path:
    """Write ``run_manifest.json`` inside a run directory."""

    return write_once_json(
        Path(directory) / MANIFEST_NAME,
        manifest.to_dict(),
        force=force,
    )


def write_metrics(
    directory: str | Path,
    metrics: dict[str, Any],
    *,
    force: bool = False,
) -> Path:
    """Write ``metrics.json`` inside a run directory."""

    if not isinstance(metrics, dict):
        raise TypeError("metrics debe ser un mapeo")
    return write_once_json(Path(directory) / METRICS_NAME, metrics, force=force)


def python_executable() -> str:
    """Return the interpreter path, useful when a report needs it."""

    return sys.executable
