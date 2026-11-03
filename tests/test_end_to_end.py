"""End-to-end test for the mock C0 pipeline (scripts 01 and 02)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT_ROOT / "configs" / "c0_mock.yaml"


def _run(script: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / script), "--config", str(CONFIG)],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_mock_pipeline_produces_real_artifacts(tmp_path: Path) -> None:
    prepare = _run("01_prepare_data.py", tmp_path)
    assert prepare.returncode == 0, prepare.stderr
    assert "Datos sintéticos" in prepare.stdout

    raw = tmp_path / "data" / "raw" / "circle_seq_mock" / "synthetic_circle_seq.parquet"
    processed = tmp_path / "data" / "processed" / "circle_seq_mock.parquet"
    splits_dir = tmp_path / "data" / "splits_mock"
    assert raw.exists()
    assert processed.exists()
    for name in ("train", "val", "test"):
        assert (splits_dir / f"{name}.parquet").exists()

    split_manifest = json.loads((splits_dir / "manifest.json").read_text(encoding="utf-8"))
    assert split_manifest["dataset"]["n_records"] == len(pd.read_parquet(processed))

    train = _run("02_finetune_c0.py", tmp_path)
    assert train.returncode == 0, train.stderr

    run_directory = tmp_path / "results" / "runs" / "EXP-MOCK-001"
    weights_directory = tmp_path / "models" / "c0" / "EXP-MOCK-001"
    assert (run_directory / "run_manifest.json").exists()
    assert (run_directory / "metrics.json").exists()
    assert (run_directory / "resolved_config.yaml").exists()
    assert (run_directory / "training_history.json").exists()
    assert (weights_directory / "pytorch_model.bin").exists()

    run_manifest = json.loads((run_directory / "run_manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_directory / "metrics.json").read_text(encoding="utf-8"))

    assert run_manifest["exp_id"] == "EXP-MOCK-001"
    assert run_manifest["status"] == "success"
    assert run_manifest["metrics"] == metrics
    assert run_manifest["data"]["processed_sha256"] == _sha256(processed)
    for name in ("train", "val", "test"):
        assert run_manifest["data"]["split_sha256"][name] == _sha256(splits_dir / f"{name}.parquet")
    assert metrics["split"] == "test"
    assert metrics["n_examples"] == 20
    assert 0.0 <= metrics["auc"] <= 1.0
    sha = run_manifest["environment"]["git_sha"]
    assert sha == "unknown" or len(sha) == 40
