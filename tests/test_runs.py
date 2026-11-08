"""Contract tests for the run layout and provenance manifest (ADR-0009)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from darwin_ann.config import TrainConfig
from darwin_ann.runs import (
    MANIFEST_NAME,
    METRICS_NAME,
    SCHEMA_VERSION,
    RunManifest,
    build_run_manifest,
    collect_environment,
    find_project_file,
    git_dirty,
    git_sha,
    require_sha256_path,
    run_dir,
    sha256_path,
    weights_dir,
    write_metrics,
    write_run_manifest,
)


def _train_config(tmp_path: Path) -> TrainConfig:
    return TrainConfig(
        results_dir=tmp_path / "results" / "runs",
        weights_dir=tmp_path / "models" / "c0",
        exp_id="EXP-TEST-001",
    )


def test_run_and_weights_dirs_use_exp_id(tmp_path: Path) -> None:
    cfg = _train_config(tmp_path)

    assert run_dir(cfg) == tmp_path / "results" / "runs" / "EXP-TEST-001"
    assert weights_dir(cfg) == tmp_path / "models" / "c0" / "EXP-TEST-001"


def test_find_project_file_finds_requirements_from_package() -> None:
    found = find_project_file("requirements.lock")

    assert found is not None
    assert found.name == "requirements.lock"
    assert found.is_file()


def test_find_project_file_returns_none_for_missing() -> None:
    assert find_project_file("definitely-not-a-project-file") is None


def test_find_project_file_rejects_empty_name() -> None:
    with pytest.raises(ValueError, match="name"):
        find_project_file("")


def test_git_sha_is_a_commit_in_this_repository() -> None:
    sha = git_sha()

    assert sha == "unknown" or (len(sha) == 40 and all(char in "0123456789abcdef" for char in sha))


def test_git_dirty_is_boolean_or_unknown() -> None:
    assert git_dirty() in (True, False, None)


def test_collect_environment_has_provenance_fields() -> None:
    environment = collect_environment()

    assert environment["python_version"]
    assert environment["torch_version"]
    assert environment["git_sha"]
    assert environment["requirements_lock_sha256"]
    assert len(environment["requirements_lock_sha256"]) == 64
    assert environment["genoarmory_source"].startswith("vendored:")


def test_sha256_path_hashes_files_and_directories(tmp_path: Path) -> None:
    single = tmp_path / "single.bin"
    single.write_bytes(b"one")
    assert sha256_path(single) == sha256_path(single)

    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "a.bin").write_bytes(b"a")
    (tree / "b.bin").write_bytes(b"b")
    first = sha256_path(tree)

    (tree / "b.bin").write_bytes(b"changed")
    second = sha256_path(tree)

    assert first != second
    assert sha256_path(tmp_path / "missing") is None


def test_require_sha256_path_rejects_missing_artifacts(tmp_path: Path) -> None:
    artifact = tmp_path / "weights.bin"
    artifact.write_bytes(b"weights")

    assert require_sha256_path(artifact, label="los pesos") == sha256_path(artifact)

    with pytest.raises(FileNotFoundError, match="los pesos"):
        require_sha256_path(tmp_path / "missing.bin", label="los pesos")


def test_build_run_manifest_includes_environment_and_weights(tmp_path: Path) -> None:
    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"weights")

    manifest = build_run_manifest(
        exp_id="EXP-TEST-001",
        model_id="mock",
        model_revision=None,
        seed=42,
        config={"training": {"lr": 0.001}},
        data={"dataset_sha256": "abc"},
        training={"epochs_run": 1},
        metrics={"test_auc": 0.5},
        weights_path=weights,
    )

    assert manifest.schema_version == SCHEMA_VERSION
    assert manifest.exp_id == "EXP-TEST-001"
    assert manifest.seed == 42
    assert manifest.status == "success"
    assert manifest.created_at
    assert manifest.weights["path"] == str(weights)
    assert manifest.weights["sha256"] == sha256_path(weights)
    assert manifest.environment["git_sha"] == git_sha()

    payload = manifest.to_dict()
    assert payload["data"] == {"dataset_sha256": "abc"}
    json.dumps(payload)


def test_manifest_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="exp_id"):
        RunManifest(exp_id="../evil", model_id="mock", seed=1, config={})
    with pytest.raises(ValueError, match="model_id"):
        RunManifest(exp_id="EXP-1", model_id="", seed=1, config={})
    with pytest.raises(ValueError, match="seed"):
        RunManifest(exp_id="EXP-1", model_id="mock", seed=-1, config={})
    with pytest.raises(ValueError, match="status"):
        RunManifest(exp_id="EXP-1", model_id="mock", seed=1, config={}, status="ready")
    with pytest.raises(TypeError, match="config"):
        RunManifest(exp_id="EXP-1", model_id="mock", seed=1, config=[])  # type: ignore[arg-type]


def test_write_manifest_and_metrics_are_write_once(tmp_path: Path) -> None:
    manifest = build_run_manifest(
        exp_id="EXP-TEST-001",
        model_id="mock",
        seed=7,
        config={},
        environment={},
    )
    directory = tmp_path / "run"
    directory.mkdir()

    manifest_path = write_run_manifest(directory, manifest)
    metrics_path = write_metrics(directory, {"test_auc": 0.75})

    assert manifest_path == directory / MANIFEST_NAME
    assert metrics_path == directory / METRICS_NAME
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["exp_id"] == "EXP-TEST-001"
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == {"test_auc": 0.75}

    # Identical content is idempotent.
    write_run_manifest(directory, manifest)
    write_metrics(directory, {"test_auc": 0.75})

    with pytest.raises(FileExistsError):
        write_metrics(directory, {"test_auc": 0.5})


def test_write_metrics_rejects_non_mapping(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="metrics"):
        write_metrics(tmp_path, [("test_auc", 0.5)])  # type: ignore[arg-type]
