"""Unit tests for the CIRCLE-Seq Data module."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from darwin_ann.config import load_config
from darwin_ann.data import (
    REQUIRED_COLUMNS,
    build_dataloaders,
    load_circle_seq,
)
from tests.support import (
    CharTokenizer,
    make_data_config,
    make_synthetic_df,
)


def _write_csv(tmp_path: Path, df: pd.DataFrame) -> Path:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "circle_seq.csv"
    df.to_csv(path, index=False)
    return path


def test_load_circle_seq_rejects_invalid_sequences(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=3, records_per_guide=2)
    df.loc[0, "guide_seq"] = "N" * 20
    _write_csv(tmp_path, df)

    with pytest.raises(ValueError, match="ACGT"):
        load_circle_seq(make_data_config(tmp_path))


def test_load_circle_seq_rejects_missing_columns(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=3, records_per_guide=2).drop(columns=["label"])
    _write_csv(tmp_path, df)

    with pytest.raises(ValueError, match="Columnas inválidas"):
        load_circle_seq(make_data_config(tmp_path))


def test_load_circle_seq_writes_processed_parquet(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=3, records_per_guide=2)
    _write_csv(tmp_path, df)
    cfg = make_data_config(tmp_path)

    loaded = load_circle_seq(cfg)

    assert cfg.processed_path.exists()
    assert list(loaded.columns) == list(REQUIRED_COLUMNS)
    assert len(loaded) == len(df)
    assert loaded["label"].dtype == "int8"


def test_build_dataloaders_shapes(tmp_path: Path) -> None:
    df = make_synthetic_df()
    loaders = build_dataloaders(df, CharTokenizer(), make_data_config(tmp_path))

    for split_name in ("train", "val", "test"):
        batch = next(iter(loaders[split_name]))
        assert batch["input_ids"].ndim == 2
        assert batch["input_ids"].shape[1] == 128
        assert batch["attention_mask"].shape == batch["input_ids"].shape
        assert batch["labels"].shape == (batch["input_ids"].shape[0],)
        assert batch["labels"].dtype == torch.long
        assert batch["attention_mask"].dtype == torch.long


def test_splits_are_guide_disjoint(tmp_path: Path) -> None:
    df = make_synthetic_df()
    loaders = build_dataloaders(df, CharTokenizer(), make_data_config(tmp_path))

    def guide_ids(loader: torch.utils.data.DataLoader) -> set[str]:
        ids: set[str] = set()
        for batch in loader:
            ids.update(batch["guide_id"])
        return ids

    train_guides = guide_ids(loaders["train"])
    val_guides = guide_ids(loaders["val"])
    test_guides = guide_ids(loaders["test"])

    assert train_guides
    assert val_guides
    assert test_guides
    assert not (train_guides & val_guides)
    assert not (train_guides & test_guides)
    assert not (val_guides & test_guides)
    assert train_guides | val_guides | test_guides == set(df["guide_id"])


def test_splits_manifest_is_written(tmp_path: Path) -> None:
    df = make_synthetic_df()
    cfg = make_data_config(tmp_path)
    build_dataloaders(df, CharTokenizer(), cfg)

    manifest_path = cfg.splits_dir / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert set(manifest["splits"]) == {"train", "val", "test"}
    for split_name in ("train", "val", "test"):
        entry = manifest["splits"][split_name]
        assert entry["n_records"] > 0
        assert entry["n_guides"] > 0
        assert len(entry["sha256"]) == 64
        assert (cfg.splits_dir / f"{split_name}.parquet").exists()


def test_load_config_from_mock() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "c0_mock.yaml"
    app = load_config(config_path)

    assert app.data.max_length == 128
    assert app.data.batch_size == 4
    assert app.seed == 42
    assert app.data.raw_dir == Path("data/raw/circle_seq_mock")


def test_build_dataloaders_rejects_too_few_guides(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=2, records_per_guide=5)

    with pytest.raises(ValueError, match="al menos 3"):
        build_dataloaders(df, CharTokenizer(), make_data_config(tmp_path))
