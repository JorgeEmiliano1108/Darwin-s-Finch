"""Fail-closed provenance verification for immutable artifacts.

This module is the single seam that decides whether a run, an attack manifest
or a C1 checkpoint can be trusted. It only reads and hashes; writing belongs to
``c1.py``, ``runs.py`` and ``attack.py``.

Every failure carries a stable ``code`` so callers can turn it into an invalid
metrics record instead of publishing partial numbers (ADR-0012).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from darwin_ann.artifacts import sha256_file
from darwin_ann.attack import ALLOWED_ATTACKS, ATTACK_RUN_SCHEMA_VERSION
from darwin_ann.config import DataConfig
from darwin_ann.plasticity import load_masks
from darwin_ann.runs import sha256_path

RUN_SCHEMA_VERSION = 1
ATTACK_SCHEMA_VERSION = ATTACK_RUN_SCHEMA_VERSION
C1_SCHEMA_VERSION = 1

PRUNING_MASKS_NAME = "pruning_masks.pt"
DIVERSITY_MASKS_NAME = "diversity_masks.pt"
PLASTICITY_NAME = "plasticity.json"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ProvenanceError(ValueError):
    """Raised when an artifact cannot be trusted.

    ``code`` is stable and machine-readable; ``str(error)`` is the Spanish
    message shown to the user.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class C1Sidecar:
    """A validated C1 sidecar and the effective masks it describes."""

    plasticity: dict[str, Any]
    masks: dict[str, torch.Tensor]
    source_exp_id: str
    source_weights_sha256: str


def is_sha256(value: object) -> bool:
    """Return ``True`` only for a lowercase 64-character SHA-256 digest."""

    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def build_data_provenance(data: DataConfig) -> dict[str, object]:
    """Describe the processed data and split files used by a run.

    The descriptor is shared by C0 and C1 manifests; it never writes or
    creates artifacts, so a missing file surfaces as ``None``.
    """

    splits_dir = Path(data.splits_dir)
    manifest = splits_dir / "manifest.json"
    return {
        "processed_path": str(data.processed_path),
        "processed_sha256": sha256_path(data.processed_path),
        "splits_dir": str(splits_dir),
        "splits_manifest_sha256": sha256_path(manifest),
        "dataset_version": data.dataset_version,
        "split_sha256": {
            name: sha256_path(splits_dir / f"{name}.parquet") for name in ("train", "val", "test")
        },
    }


def read_json_object(path: str | Path, *, code: str) -> dict[str, Any]:
    """Read a JSON object or raise :class:`ProvenanceError` with ``code``."""

    target = Path(path)
    if not target.exists():
        raise ProvenanceError(code, f"No existe {target}")
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProvenanceError(code, f"{target} no contiene JSON válido") from exc
    if not isinstance(payload, dict):
        raise ProvenanceError(code, f"{target} no contiene un objeto JSON")
    return payload


def verify_run_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    """Validate the structure and success status of a run manifest."""

    target = Path(path)
    if manifest.get("schema_version") != RUN_SCHEMA_VERSION:
        raise ProvenanceError(
            "invalid_run_schema", f"El run manifest {target} tiene un esquema desconocido"
        )
    if manifest.get("status") != "success":
        raise ProvenanceError(
            "run_not_successful",
            f"El run {manifest.get('exp_id')} no terminó con éxito",
        )
    exp_id = manifest.get("exp_id")
    if not isinstance(exp_id, str) or not exp_id:
        raise ProvenanceError("missing_exp_id", f"El run manifest {target} no declara exp_id")
    seed = manifest.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ProvenanceError(
            "missing_seed", f"El run manifest {target} no declara una semilla válida"
        )
    weights = manifest.get("weights")
    if (
        not isinstance(weights, dict)
        or not isinstance(weights.get("path"), str)
        or not weights["path"]
    ):
        raise ProvenanceError("missing_weights", f"El run manifest {target} no declara pesos")


def verify_attack_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    """Validate the structure of an attack manifest and its attack matrix."""

    target = Path(path)
    if manifest.get("schema_version") != ATTACK_SCHEMA_VERSION:
        raise ProvenanceError(
            "invalid_attack_schema",
            f"El manifiesto de ataques {target} tiene un esquema desconocido",
        )
    if not isinstance(manifest.get("source_exp_id"), str) or not manifest["source_exp_id"]:
        raise ProvenanceError(
            "missing_attack_source",
            f"El manifiesto de ataques {target} no declara source_exp_id",
        )
    if not is_sha256(manifest.get("model_hash")):
        raise ProvenanceError(
            "missing_attack_model_hash",
            f"El manifiesto de ataques {target} no declara un model_hash SHA-256",
        )
    if not isinstance(manifest.get("split_hash"), str) or not manifest["split_hash"]:
        raise ProvenanceError(
            "missing_attack_split_hash",
            f"El manifiesto de ataques {target} no declara split_hash",
        )
    runs = manifest.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ProvenanceError(
            "empty_attack_manifest",
            f"El manifiesto de ataques {target} no contiene ataques",
        )
    for run in runs:
        if not isinstance(run, dict):
            raise ProvenanceError(
                "invalid_attack_run", f"El manifiesto {target} contiene un ataque inválido"
            )
        if run.get("attack") not in ALLOWED_ATTACKS:
            raise ProvenanceError(
                "invalid_attack_run", f"El manifiesto {target} contiene un ataque desconocido"
            )
        epsilon = run.get("epsilon")
        iterations = run.get("iterations")
        if (
            not isinstance(epsilon, (int, float))
            or isinstance(epsilon, bool)
            or not 0.0 <= float(epsilon) <= 1.0
        ):
            raise ProvenanceError(
                "invalid_attack_run", f"El manifiesto {target} contiene un epsilon inválido"
            )
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
            raise ProvenanceError(
                "invalid_attack_run", f"El manifiesto {target} contiene iteraciones inválidas"
            )
        if not is_sha256(run.get("cache_key")):
            raise ProvenanceError(
                "invalid_attack_run", f"El manifiesto {target} contiene una cache_key inválida"
            )


def is_c1_checkpoint(weights_path: str | Path) -> bool:
    """Return ``True`` when a directory contains any C1-specific artifact."""

    path = Path(weights_path)
    return any(
        (path / name).exists()
        for name in (PLASTICITY_NAME, PRUNING_MASKS_NAME, DIVERSITY_MASKS_NAME)
    )


def load_c1_sidecar(
    weights_path: str | Path,
    *,
    expected_source_exp_id: str | None = None,
    expected_source_weights_sha256: str | None = None,
) -> C1Sidecar:
    """Load and verify a C1 sidecar, its masks and its source identity."""

    path = Path(weights_path)
    if path.is_file():
        path = path.parent
    if not path.is_dir():
        raise ProvenanceError("missing_c1_checkpoint", f"No existe el checkpoint de C1: {path}")

    plasticity_path = path / PLASTICITY_NAME
    payload = read_json_object(plasticity_path, code="missing_c1_sidecar")
    if payload.get("schema_version") != C1_SCHEMA_VERSION:
        raise ProvenanceError(
            "invalid_c1_schema",
            f"El sidecar {plasticity_path} tiene un esquema desconocido",
        )

    source_exp_id = payload.get("source_exp_id")
    if not isinstance(source_exp_id, str) or not source_exp_id:
        raise ProvenanceError(
            "invalid_c1_sidecar", f"El sidecar {plasticity_path} no declara source_exp_id"
        )
    source_hash = payload.get("source_weights_sha256")
    if not is_sha256(source_hash):
        raise ProvenanceError(
            "invalid_c1_sidecar",
            f"El sidecar {plasticity_path} no declara un source_weights_sha256 SHA-256",
        )
    _validate_homeostasis(payload, plasticity_path)

    pruning_path = path / PRUNING_MASKS_NAME
    diversity_path = path / DIVERSITY_MASKS_NAME
    _verify_mask_hash(
        pruning_path,
        payload.get("pruning_masks_sha256"),
        label="pruning",
        sidecar=plasticity_path,
    )
    _verify_mask_hash(
        diversity_path,
        payload.get("diversity_masks_sha256"),
        label="diversity",
        sidecar=plasticity_path,
    )

    try:
        pruning = load_masks(pruning_path)
        diversity = load_masks(diversity_path)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ProvenanceError(
            "invalid_c1_masks", f"No se pudieron cargar las máscaras de C1: {exc}"
        ) from exc

    if set(pruning) != set(diversity):
        raise ProvenanceError(
            "c1_mask_keys_mismatch",
            f"Las máscaras de pruning y diversity no cubren las mismas capas en {path}",
        )
    for name in pruning:
        if pruning[name].shape != diversity[name].shape:
            raise ProvenanceError(
                "c1_mask_shape_mismatch",
                f"La máscara {name!r} tiene formas distintas en pruning y diversity",
            )
        if bool((diversity[name] & ~pruning[name]).any()):
            raise ProvenanceError(
                "c1_diversity_exceeds_pruning",
                f"La máscara de diversidad {name!r} reactiva sinapsis podadas",
            )

    if expected_source_exp_id is not None and source_exp_id != expected_source_exp_id:
        raise ProvenanceError(
            "c1_source_exp_mismatch",
            f"El C1 declara la fuente {source_exp_id!r}, no {expected_source_exp_id!r}",
        )
    if expected_source_weights_sha256 is not None and source_hash != expected_source_weights_sha256:
        raise ProvenanceError(
            "c1_source_weights_mismatch",
            "Los pesos del C0 declarados por el C1 no coinciden con el manifiesto fuente",
        )

    return C1Sidecar(
        plasticity=payload,
        masks=diversity,
        source_exp_id=source_exp_id,
        source_weights_sha256=source_hash,
    )


def _validate_homeostasis(payload: dict[str, Any], plasticity_path: Path) -> None:
    """Validate optional homeostasis fields; legacy sidecars declare none."""

    if "homeostasis" not in payload:
        return
    if not isinstance(payload["homeostasis"], bool):
        raise ProvenanceError(
            "invalid_c1_sidecar", f"El sidecar {plasticity_path} declara una homeóstasis inválida"
        )
    if not payload["homeostasis"]:
        return
    coefficient = payload.get("homeostasis_coefficient")
    target_mean = payload.get("homeostasis_target_mean")
    target_variance = payload.get("homeostasis_target_variance")
    valid = (
        isinstance(coefficient, (int, float))
        and not isinstance(coefficient, bool)
        and 0.0 <= float(coefficient) <= 1.0
        and isinstance(target_mean, (int, float))
        and not isinstance(target_mean, bool)
        and isinstance(target_variance, (int, float))
        and not isinstance(target_variance, bool)
        and float(target_variance) > 0.0
    )
    if not valid:
        raise ProvenanceError(
            "invalid_c1_sidecar",
            f"El sidecar {plasticity_path} declara parámetros de homeóstasis inválidos",
        )


def _verify_mask_hash(
    path: Path,
    expected: object,
    *,
    label: str,
    sidecar: Path,
) -> None:
    if not is_sha256(expected):
        raise ProvenanceError(
            "invalid_c1_sidecar",
            f"El sidecar {sidecar} no declara el hash SHA-256 de la máscara {label}",
        )
    if not path.exists():
        raise ProvenanceError("missing_c1_masks", f"Falta la máscara {label} en {path.parent}")
    if sha256_file(path) != expected:
        raise ProvenanceError(
            "c1_mask_hash_mismatch",
            f"La máscara {label} no coincide con el hash de su sidecar",
        )


__all__ = [
    "ATTACK_SCHEMA_VERSION",
    "C1_SCHEMA_VERSION",
    "DIVERSITY_MASKS_NAME",
    "PLASTICITY_NAME",
    "PRUNING_MASKS_NAME",
    "RUN_SCHEMA_VERSION",
    "C1Sidecar",
    "ProvenanceError",
    "build_data_provenance",
    "is_c1_checkpoint",
    "is_sha256",
    "load_c1_sidecar",
    "read_json_object",
    "verify_attack_manifest",
    "verify_run_manifest",
]
