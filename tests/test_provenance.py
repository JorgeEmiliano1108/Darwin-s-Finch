"""Contract tests for the shared data provenance descriptor."""

from __future__ import annotations

from pathlib import Path

from darwin_ann.config import DataConfig
from darwin_ann.provenance import build_data_provenance
from darwin_ann.runs import sha256_path


def _data_config(tmp_path: Path) -> DataConfig:
    return DataConfig(
        raw_dir=tmp_path / "raw",
        processed_path=tmp_path / "processed.parquet",
        splits_dir=tmp_path / "splits",
    )


def test_build_data_provenance_hashes_processed_and_split_files(tmp_path: Path) -> None:
    cfg = _data_config(tmp_path)
    cfg.splits_dir.mkdir()
    cfg.processed_path.write_bytes(b"processed")
    for name in ("train", "val", "test"):
        (cfg.splits_dir / f"{name}.parquet").write_bytes(name.encode())

    payload = build_data_provenance(cfg)

    assert payload["processed_path"] == str(cfg.processed_path)
    assert payload["processed_sha256"] == sha256_path(cfg.processed_path)
    assert payload["splits_dir"] == str(cfg.splits_dir)
    assert payload["splits_manifest_sha256"] is None
    assert payload["split_sha256"] == {
        name: sha256_path(cfg.splits_dir / f"{name}.parquet") for name in ("train", "val", "test")
    }


def test_build_data_provenance_includes_the_splits_manifest(tmp_path: Path) -> None:
    cfg = _data_config(tmp_path)
    cfg.splits_dir.mkdir()
    cfg.processed_path.write_bytes(b"processed")
    manifest = cfg.splits_dir / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")

    payload = build_data_provenance(cfg)

    assert payload["splits_manifest_sha256"] == sha256_path(manifest)


def test_build_data_provenance_propagates_the_dataset_version(tmp_path: Path) -> None:
    cfg = DataConfig(
        raw_dir=tmp_path / "raw",
        processed_path=tmp_path / "processed.parquet",
        splits_dir=tmp_path / "splits",
        dataset_version="circle-seq-2026.1",
    )

    payload = build_data_provenance(cfg)

    assert payload["dataset_version"] == "circle-seq-2026.1"


def test_build_data_provenance_without_a_dataset_version(tmp_path: Path) -> None:
    payload = build_data_provenance(_data_config(tmp_path))

    assert payload["dataset_version"] is None
