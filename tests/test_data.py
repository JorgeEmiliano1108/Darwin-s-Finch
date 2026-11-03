"""Contract tests for the CIRCLE-Seq Data module (ADR-0006, ADR-0008)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from darwin_ann.config import DataConfig, load_config
from darwin_ann.data import (
    REQUIRED_COLUMNS,
    build_dataloaders,
    generate_synthetic_circle_seq,
    load_circle_seq,
    load_splits,
    prepare_splits,
    validate_circle_seq,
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


def _row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "record_id": "R1",
        "guide_id": "G1",
        "guide_seq": "ACGTACGTACGTACGTACGT",
        "target_seq": "ACGTACGTACGTACGTACGA",
        "label": 1,
        "chrom": "chr1",
        "pos": 1,
        "strand": "+",
        "mismatches": 1,
        "bulge_type": "none",
        "source_assay": "CIRCLE-Seq",
    }
    row.update(overrides)
    return row


def _frame(*rows: dict[str, object]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(REQUIRED_COLUMNS))


# ---------------------------------------------------------------------------
# Ingestion and validation
# ---------------------------------------------------------------------------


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


def test_load_circle_seq_is_write_once(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=3, records_per_guide=2)
    _write_csv(tmp_path, df)
    cfg = make_data_config(tmp_path)
    load_circle_seq(cfg)

    original = cfg.processed_path.read_bytes()
    load_circle_seq(cfg)

    assert cfg.processed_path.read_bytes() == original


def test_dna_bulge_is_a_gap_in_target() -> None:
    row = _row(
        target_seq="ACGTACGTACGTACGTACG-",
        mismatches=0,
        bulge_type="DNA",
    )

    validated = validate_circle_seq(_frame(row))

    assert validated.loc[0, "bulge_type"] == "DNA"


def test_rna_bulge_is_a_gap_in_guide() -> None:
    row = _row(
        guide_seq="ACGTACGTACGTACGTA-CGT",
        target_seq="ACGTACGTACGTACGTATCGT",
        mismatches=0,
        bulge_type="RNA",
    )

    validated = validate_circle_seq(_frame(row))

    assert validated.loc[0, "bulge_type"] == "RNA"


def test_bulge_type_must_match_the_gap_side() -> None:
    with pytest.raises(ValueError, match="bulge_type"):
        validate_circle_seq(
            _frame(_row(target_seq="ACGTACGTACGTACGTACG-", mismatches=0, bulge_type="none"))
        )


def test_gaps_on_both_sides_are_rejected() -> None:
    with pytest.raises(ValueError, match="gaps en guide_seq y target_seq"):
        validate_circle_seq(
            _frame(
                _row(
                    guide_seq="ACGTACGTACGTACGTA-CGT",
                    target_seq="ACGTACGTACGTACGTACG-T",
                    mismatches=0,
                    bulge_type="RNA",
                )
            )
        )


def test_mismatches_ignore_gaps() -> None:
    # One DNA gap and one real mismatch.
    row = _row(target_seq="ACGTACGTACGTACGTACG-", mismatches=0, bulge_type="DNA")
    validated = validate_circle_seq(_frame(row))
    assert validated.loc[0, "mismatches"] == 0

    row = _row(target_seq="ACGTACGTACGTACGTACG-".replace("C", "A", 1), mismatches=1)
    row["bulge_type"] = "DNA"
    validated = validate_circle_seq(_frame(row))
    assert validated.loc[0, "mismatches"] == 1


def test_guide_must_have_twenty_non_gap_bases() -> None:
    with pytest.raises(ValueError, match="exactamente 20"):
        validate_circle_seq(_frame(_row(guide_seq="ACGT", target_seq="ACGA", mismatches=1)))


def test_pos_is_one_based() -> None:
    with pytest.raises(ValueError, match="1-based"):
        validate_circle_seq(_frame(_row(pos=0)))


def test_mismatch_column_must_be_consistent() -> None:
    with pytest.raises(ValueError, match="mismatches"):
        validate_circle_seq(_frame(_row(mismatches=3)))


def test_duplicate_sequence_pairs_are_rejected() -> None:
    first = _row()
    second = _row(record_id="R2")

    with pytest.raises(ValueError, match="duplicados"):
        validate_circle_seq(_frame(first, second))


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def test_prepare_splits_is_guide_disjoint_and_covers_everything(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=12, records_per_guide=5)
    splits = prepare_splits(df, make_data_config(tmp_path))

    guides = {name: set(split["guide_id"]) for name, split in splits.items()}

    assert guides["train"]
    assert guides["val"]
    assert guides["test"]
    assert not (guides["train"] & guides["val"])
    assert not (guides["train"] & guides["test"])
    assert not (guides["val"] & guides["test"])
    assert guides["train"] | guides["val"] | guides["test"] == set(df["guide_id"])


def test_prepare_splits_respects_widened_tolerance(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=12, records_per_guide=5)
    cfg = make_data_config(tmp_path)
    splits = prepare_splits(df, cfg)

    largest_guide_share = df["guide_id"].value_counts().max() / len(df)
    tolerance = max(cfg.split_tolerance, 1.5 * largest_guide_share)
    total_positive = int(df["label"].sum())

    for name, ratio in (("train", 0.8), ("val", 0.1), ("test", 0.1)):
        split = splits[name]
        assert abs(len(split) / len(df) - ratio) <= tolerance
        assert abs(int(split["label"].sum()) / total_positive - ratio) <= tolerance
        assert split["label"].nunique() == 2


def test_prepare_splits_is_deterministic_for_a_seed(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=12, records_per_guide=5)
    first = prepare_splits(df, make_data_config(tmp_path / "a"))
    second = prepare_splits(df, make_data_config(tmp_path / "b"))

    for name in ("train", "val", "test"):
        assert first[name]["record_id"].tolist() == second[name]["record_id"].tolist()


def test_prepare_splits_manifest_has_hashes_and_counts(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=12, records_per_guide=5)
    cfg = make_data_config(tmp_path)
    prepare_splits(df, cfg)

    manifest = json.loads((cfg.splits_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["seed"] == cfg.seed
    assert manifest["schema_version"] == 1
    assert manifest["dataset"]["n_records"] == len(df)
    assert manifest["dataset"]["n_guides"] == df["guide_id"].nunique()
    assert len(manifest["dataset"]["sha256"]) == 64
    assert set(manifest["splits"]) == {"train", "val", "test"}
    for name in ("train", "val", "test"):
        entry = manifest["splits"][name]
        assert entry["n_records"] > 0
        assert entry["n_guides"] > 0
        assert 0.0 <= entry["positive_rate"] <= 1.0
        assert len(entry["sha256"]) == 64
        assert (cfg.splits_dir / f"{name}.parquet").exists()


def test_load_splits_round_trips_and_verifies_hashes(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=12, records_per_guide=5)
    cfg = make_data_config(tmp_path)
    prepared = prepare_splits(df, cfg)

    loaded = load_splits(cfg)

    for name in ("train", "val", "test"):
        pd.testing.assert_frame_equal(loaded[name], prepared[name])

    path = cfg.splits_dir / "val.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, "pos"] = frame.loc[0, "pos"] + 1
    frame.to_parquet(path, index=False)

    with pytest.raises(ValueError, match="alterados"):
        load_splits(cfg)


def test_load_splits_reports_missing_artifacts(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="prepare_splits"):
        load_splits(make_data_config(tmp_path))


def test_prepare_splits_requires_three_guides(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=2, records_per_guide=5)

    with pytest.raises(ValueError, match="al menos 3"):
        prepare_splits(df, make_data_config(tmp_path))


# ---------------------------------------------------------------------------
# DataLoaders
# ---------------------------------------------------------------------------


def test_build_dataloaders_shapes(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=12, records_per_guide=5)
    cfg = make_data_config(tmp_path)
    splits = prepare_splits(df, cfg)
    loaders = build_dataloaders(splits, CharTokenizer(), cfg)

    for split_name in ("train", "val", "test"):
        batch = next(iter(loaders[split_name]))
        assert batch["input_ids"].ndim == 2
        assert batch["input_ids"].shape[1] == 128
        assert batch["attention_mask"].shape == batch["input_ids"].shape
        assert batch["labels"].shape == (batch["input_ids"].shape[0],)
        assert batch["labels"].dtype == torch.long
        assert batch["attention_mask"].dtype == torch.long


def test_build_dataloaders_does_not_touch_split_artifacts(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=12, records_per_guide=5)
    cfg = make_data_config(tmp_path)
    splits = prepare_splits(df, cfg)
    before = {
        path.name: (path.stat().st_mtime_ns, path.read_bytes()) for path in cfg.splits_dir.iterdir()
    }

    build_dataloaders(splits, CharTokenizer(), cfg)

    after = {
        path.name: (path.stat().st_mtime_ns, path.read_bytes()) for path in cfg.splits_dir.iterdir()
    }
    assert before == after


def test_build_dataloaders_rejects_missing_split_names(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=12, records_per_guide=5)
    cfg = make_data_config(tmp_path)
    splits = prepare_splits(df, cfg)

    with pytest.raises(ValueError, match="Splits inválidos"):
        build_dataloaders({"train": splits["train"]}, CharTokenizer(), cfg)


# ---------------------------------------------------------------------------
# Synthetic generator and config integration
# ---------------------------------------------------------------------------


def test_synthetic_generator_is_valid_and_deterministic() -> None:
    cfg = DataConfig(
        synthetic=True,
        synthetic_guides=12,
        synthetic_records_per_guide=7,
        seed=3,
    )

    first = generate_synthetic_circle_seq(cfg)
    second = generate_synthetic_circle_seq(cfg)

    pd.testing.assert_frame_equal(first, second)
    assert first["guide_id"].nunique() == 12
    assert set(first["label"].unique()) == {0, 1}
    assert set(first["bulge_type"].unique()) == {"none", "DNA", "RNA"}
    assert list(first.columns) == list(REQUIRED_COLUMNS)


def test_load_config_from_mock() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "c0_mock.yaml"
    app = load_config(config_path)

    assert app.data.max_length == 128
    assert app.data.batch_size == 4
    assert app.seed == 42
    assert app.data.raw_dir == Path("data/raw/circle_seq_mock")
