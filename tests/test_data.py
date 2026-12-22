"""Contract tests for the CIRCLE-Seq Data module (ADR-0006, ADR-0008)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch

from darwin_ann.config import DataConfig, load_config
from darwin_ann.data import (
    REQUIRED_COLUMNS,
    build_dataloaders,
    cross_guide_target_conflicts,
    detect_split_leaks,
    generate_synthetic_circle_seq,
    load_circle_seq,
    load_splits,
    plan_splits,
    prepare_folds,
    prepare_splits,
    quarantine_cross_guide_targets,
    validate_circle_seq,
)
from darwin_ann.sources import NegativePolicy, build_labeled_dataset
from tests.support import (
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


def test_cross_guide_target_conflicts_can_be_quarantined() -> None:
    guide_a = "ACGTACGTACGTACGTACGT"
    guide_b = "TTTTACGTACGTACGTACGT"
    target_a = "ACGTACGTACGTACGTACGT"
    target_b = "ACGTACGTACGTACGTACGA"  # un mismatch con target_a
    frame = pd.DataFrame(
        [
            {"guide_seq": guide_a, "target_seq": target_a},
            {"guide_seq": guide_a, "target_seq": "GGGGACGTACGTACGTACGT"},
            {"guide_seq": guide_b, "target_seq": target_b},
            {"guide_seq": guide_b, "target_seq": "CCCCACGTACGTACGTACGT"},
        ]
    )

    conflicts = cross_guide_target_conflicts(frame, identity=0.9)
    assert conflicts == ((guide_a, guide_b, target_a, target_b),)

    kept, manifest = quarantine_cross_guide_targets(frame, identity=0.9)
    assert cross_guide_target_conflicts(kept, identity=0.9) == ()
    assert len(kept) == 2
    assert manifest["n_pairs"] == 1
    assert manifest["n_targets"] == 2
    assert manifest["targets"] == sorted([target_a, target_b])


def test_source_assay_is_declared_provenance_not_a_constant() -> None:
    row = _row(source_assay="Yan2020-benchmark")

    validated = validate_circle_seq(_frame(row))

    assert validated.loc[0, "source_assay"] == "Yan2020-benchmark"


def test_source_assay_cannot_be_empty() -> None:
    row = _row(source_assay="  ")

    with pytest.raises(ValueError, match="source_assay"):
        validate_circle_seq(_frame(row))


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def test_prepare_splits_is_guide_disjoint_and_covers_everything(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    splits = prepare_splits(df, make_data_config(tmp_path))

    guides = {name: set(split["guide_id"]) for name, split in splits.items()}

    assert guides["train"]
    assert guides["val"]
    assert guides["test"]
    assert not (guides["train"] & guides["val"])
    assert not (guides["train"] & guides["test"])
    assert not (guides["val"] & guides["test"])
    assert guides["train"] | guides["val"] | guides["test"] == set(df["guide_id"])


def _dominant_frame(*, dominant_records: int = 30, others: int = 6) -> pd.DataFrame:
    """A frame where one guide holds most records, so 80/10/10 is unreachable."""

    rows: list[dict[str, object]] = []
    guide = "ACGTACGTACGTACGTACGT"
    count = 0
    for first in range(20):
        for second in range(first + 1, 20):
            if count >= dominant_records:
                break
            target = list(guide)
            target[first] = "ACGT"[("ACGT".index(guide[first]) + 1) % 4]
            target[second] = "ACGT"[("ACGT".index(guide[second]) + 2) % 4]
            rows.append(
                _row(
                    record_id=f"D{count:03d}",
                    guide_id="G_dom",
                    guide_seq=guide,
                    target_seq="".join(target),
                    label=count % 2,
                    mismatches=2,
                )
            )
            count += 1
        if count >= dominant_records:
            break
    for index in range(others):
        other = "".join("ACGT"[(i + index) % 4] for i in range(20))
        for label in (0, 1):
            target = list(other)
            position = (index * 2 + label) % 20
            target[position] = "A" if other[position] != "A" else "C"
            rows.append(
                _row(
                    record_id=f"O{index:03d}_{label}",
                    guide_id=f"G{index:03d}",
                    guide_seq=other,
                    target_seq="".join(target),
                    label=label,
                    mismatches=1,
                )
            )
    return _frame(*rows)


def test_prepare_splits_rejects_ratios_the_groups_cannot_support(tmp_path: Path) -> None:
    df = _dominant_frame()
    cfg = make_data_config(tmp_path)

    with pytest.raises(ValueError, match="concentra"):
        prepare_splits(df, cfg)


def test_prepare_splits_requires_explicit_opt_in_for_relaxed_tolerance(
    tmp_path: Path,
) -> None:
    df = _dominant_frame()
    cfg = make_data_config(
        tmp_path,
        relaxed_split_tolerance=True,
        target_identity=None,
        min_holdout_groups=1,
    )
    splits = prepare_splits(df, cfg)

    manifest = json.loads((cfg.splits_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["tolerance_mode"] == "relaxed"
    assert manifest["tolerance"] > cfg.split_tolerance
    for name in ("train", "val", "test"):
        assert splits[name]["label"].nunique() == 2


def test_prepare_splits_manifest_separates_guides_from_unique_sequences(
    tmp_path: Path,
) -> None:
    df = make_synthetic_df(n_guides=6, records_per_guide=2)
    shared = df.loc[df["guide_id"] == "G000", "guide_seq"].iloc[0]
    mask = df["guide_id"] == "G001"
    df.loc[mask, "guide_seq"] = shared
    df.loc[mask, "target_seq"] = [shared[:19] + base for base in "ACGT"[: int(mask.sum())]]
    df.loc[mask, "mismatches"] = 1
    cfg = make_data_config(tmp_path, target_identity=None, min_holdout_groups=1)
    prepare_splits(df, cfg)

    manifest = json.loads((cfg.splits_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"]["n_guides"] == df["guide_id"].nunique()
    assert manifest["dataset"]["n_unique_guide_seqs"] == df["guide_seq"].nunique()
    assert manifest["dataset"]["n_unique_guide_seqs"] < manifest["dataset"]["n_guides"]
    for name in ("train", "val", "test"):
        entry = manifest["splits"][name]
        assert entry["n_unique_guide_seqs"] <= entry["n_guides"]


def test_prepare_splits_is_deterministic_for_a_seed(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    first = prepare_splits(df, make_data_config(tmp_path / "a"))
    second = prepare_splits(df, make_data_config(tmp_path / "b"))

    for name in ("train", "val", "test"):
        assert first[name]["record_id"].tolist() == second[name]["record_id"].tolist()


def test_load_splits_accepts_the_split_seed_of_the_artifacts(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    cfg = make_data_config(tmp_path)
    prepare_splits(df, cfg)

    trial = make_data_config(tmp_path, seed=cfg.seed + 1, split_seed=cfg.seed)
    assert set(load_splits(trial)) == {"train", "val", "test"}

    with pytest.raises(ValueError, match="seed"):
        load_splits(make_data_config(tmp_path, seed=cfg.seed + 1))
    with pytest.raises(ValueError, match="seed"):
        load_splits(make_data_config(tmp_path, seed=cfg.seed + 1, split_seed=cfg.seed + 1))


def test_prepare_splits_manifest_has_hashes_and_counts(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    cfg = make_data_config(tmp_path)
    prepare_splits(df, cfg)

    manifest = json.loads((cfg.splits_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["seed"] == cfg.seed
    assert manifest["schema_version"] == 2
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
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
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


def test_plan_splits_is_pure(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    cfg = make_data_config(tmp_path)

    plan = plan_splits(df, cfg)

    assert set(plan.splits) == {"train", "val", "test"}
    assert plan.grouping["unit"] == "guide_seq"
    assert not cfg.splits_dir.exists()


def test_load_splits_rejects_a_legacy_manifest(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    cfg = make_data_config(tmp_path)
    prepare_splits(df, cfg)
    path = cfg.splits_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 1
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="obsoleto"):
        load_splits(cfg)


def test_load_splits_rejects_a_manifest_from_another_grouping(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    prepare_splits(
        df,
        make_data_config(tmp_path, homology_identity=0.8, relaxed_split_tolerance=True),
    )

    with pytest.raises(ValueError, match="mode"):
        load_splits(make_data_config(tmp_path))


def test_min_holdout_groups_rejects_a_single_group_holdout(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=6, records_per_guide=5)

    with pytest.raises(ValueError, match="min_holdout_groups"):
        prepare_splits(df, make_data_config(tmp_path, min_holdout_groups=2))


def test_default_min_holdout_groups_rejects_a_single_group_holdout(tmp_path: Path) -> None:
    # The default must be the safe protocol (two groups per holdout), not one:
    # a single-group holdout cannot derive cross-guide negatives.
    df = make_synthetic_df(n_guides=6, records_per_guide=5)

    with pytest.raises(ValueError, match="min_holdout_groups"):
        prepare_splits(df, make_data_config(tmp_path))


def test_prepare_splits_requires_three_guides(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=2, records_per_guide=5)

    with pytest.raises(ValueError, match="al menos 3"):
        prepare_splits(df, make_data_config(tmp_path))


# ---------------------------------------------------------------------------
# DataLoaders
# ---------------------------------------------------------------------------


def test_build_dataloaders_shapes(tmp_path: Path, real_tokenizer: Any) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    cfg = make_data_config(tmp_path)
    splits = prepare_splits(df, cfg)
    loaders = build_dataloaders(splits, real_tokenizer, cfg)

    for split_name in ("train", "val", "test"):
        batch = next(iter(loaders[split_name]))
        assert batch["input_ids"].ndim == 2
        assert batch["input_ids"].shape[1] == cfg.max_length
        assert batch["attention_mask"].shape == batch["input_ids"].shape
        assert batch["labels"].shape == (batch["input_ids"].shape[0],)
        assert batch["labels"].dtype == torch.long
        assert batch["attention_mask"].dtype == torch.long
        assert len(batch["record_id"]) == batch["input_ids"].shape[0]
        assert len(batch["guide_seq"]) == batch["input_ids"].shape[0]


def test_build_dataloaders_does_not_touch_split_artifacts(
    tmp_path: Path, real_tokenizer: Any
) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    cfg = make_data_config(tmp_path)
    splits = prepare_splits(df, cfg)
    before = {
        path.name: (path.stat().st_mtime_ns, path.read_bytes()) for path in cfg.splits_dir.iterdir()
    }

    build_dataloaders(splits, real_tokenizer, cfg)

    after = {
        path.name: (path.stat().st_mtime_ns, path.read_bytes()) for path in cfg.splits_dir.iterdir()
    }
    assert before == after


def test_build_dataloaders_rejects_missing_split_names(tmp_path: Path, real_tokenizer: Any) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    cfg = make_data_config(tmp_path)
    splits = prepare_splits(df, cfg)

    with pytest.raises(ValueError, match="Splits inválidos"):
        build_dataloaders({"train": splits["train"]}, real_tokenizer, cfg)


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


def test_load_synthetic_config() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "c0_synthetic.yaml"
    app = load_config(config_path)

    assert app.data.max_length == 32
    assert app.data.batch_size == 4
    assert app.seed == 42
    assert app.data.raw_dir == Path("data/raw/circle_seq_synthetic")


# ---------------------------------------------------------------------------
# Homology and chromosome grouping (T-102)
# ---------------------------------------------------------------------------


def _grouped_frame(sequences: dict[str, str], *, records: int = 4) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for guide_index, (guide_id, sequence) in enumerate(sequences.items()):
        for record in range(records):
            target = list(sequence)
            position = record % 20
            target[position] = next(base for base in "ACGT" if base != target[position])
            rows.append(
                {
                    "record_id": f"R{guide_index:03d}_{record:02d}",
                    "guide_id": guide_id,
                    "guide_seq": sequence,
                    "target_seq": "".join(target),
                    "label": record % 2,
                    "chrom": f"chr{guide_index + 1}",
                    "pos": 100 + record,
                    "strand": "+",
                    "mismatches": 1,
                    "bulge_type": "none",
                    "source_assay": "CIRCLE-Seq",
                }
            )
    return pd.DataFrame(rows, columns=list(REQUIRED_COLUMNS))


def _homology_sequences() -> dict[str, str]:
    base = "ACGTACGTACGTACGTACGT"
    return {
        "G000": base,
        "G001": "ACGTACGTACGTACGTACGA",  # un mismatch con G000
        "G002": "TTTTACGTACGTACGTACGT",
        "G003": "GGGGACGTACGTACGTACGT",
        "G004": "CCCCACGTACGTACGTACGT",
        "G005": "AAAATTTTGGGGCCCCAAAA",
        "G006": "TTTTGGGGCCCCAAAATTTT",
        "G007": "GGGGCCCCAAAATTTTGGGG",
    }


def test_homology_keeps_similar_guides_in_the_same_split(tmp_path: Path) -> None:
    df = _grouped_frame(_homology_sequences())
    cfg = make_data_config(
        tmp_path,
        homology_identity=0.8,
        relaxed_split_tolerance=True,
        min_holdout_groups=1,
    )

    splits = prepare_splits(df, cfg)
    location = {guide: name for name, split in splits.items() for guide in split["guide_id"]}

    assert location["G000"] == location["G001"]
    assert set(location) == set(df["guide_id"])


def test_homology_split_keeps_chromosomes_disjoint(tmp_path: Path) -> None:
    df = _grouped_frame(_homology_sequences())
    cfg = make_data_config(
        tmp_path,
        homology_identity=0.8,
        relaxed_split_tolerance=True,
        min_holdout_groups=1,
    )

    splits = prepare_splits(df, cfg)
    chromosomes = {name: set(split["chrom"]) for name, split in splits.items()}

    assert not (chromosomes["train"] & chromosomes["val"])
    assert not (chromosomes["train"] & chromosomes["test"])
    assert not (chromosomes["val"] & chromosomes["test"])


def test_chromosome_holdout_lands_in_test(tmp_path: Path) -> None:
    sequences = [
        "ACGTACGTACGTACGTACGT",
        "TTTTACGTACGTACGTACGT",
        "GGGGACGTACGTACGTACGT",
        "CCCCACGTACGTACGTACGT",
        "AAAATTTTGGGGCCCCAAAA",
        "TTTTGGGGCCCCAAAATTTT",
        "GGGGCCCCAAAATTTTGGGG",
        "CCCCAAAATTTTGGGGCCCC",
        "ACACACACACACACACACAC",
        "TGTGTGTGTGTGTGTGTGTG",
        "AGAGAGAGAGAGAGAGAGAG",
        "CTCTCTCTCTCTCTCTCTCT",
    ]
    df = _grouped_frame({f"G{index:03d}": sequence for index, sequence in enumerate(sequences)})
    cfg = make_data_config(
        tmp_path,
        homology_identity=0.95,
        holdout_chromosomes=("chr3",),
        target_identity=None,
        min_holdout_groups=1,
    )

    splits = prepare_splits(df, cfg)

    assert "chr3" in set(splits["test"]["chrom"])
    assert "chr3" not in set(splits["train"]["chrom"])
    assert "chr3" not in set(splits["val"]["chrom"])


def test_homology_manifest_records_grouping(tmp_path: Path) -> None:
    df = _grouped_frame(_homology_sequences())
    cfg = make_data_config(
        tmp_path,
        homology_identity=0.8,
        holdout_chromosomes=("chr1",),
        relaxed_split_tolerance=True,
        min_holdout_groups=1,
    )
    prepare_splits(df, cfg)

    manifest = json.loads((cfg.splits_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["grouping"]["mode"] == "homology_chromosome"
    assert manifest["grouping"]["homology_identity"] == pytest.approx(0.8)
    assert manifest["grouping"]["holdout_chromosomes"] == ["chr1"]
    assert manifest["grouping"]["n_groups"] < df["guide_id"].nunique()


def test_homology_split_is_deterministic(tmp_path: Path) -> None:
    df = _grouped_frame(_homology_sequences())
    first = prepare_splits(
        df,
        make_data_config(
            tmp_path / "a",
            homology_identity=0.8,
            relaxed_split_tolerance=True,
            min_holdout_groups=1,
        ),
    )
    second = prepare_splits(
        df,
        make_data_config(
            tmp_path / "b",
            homology_identity=0.8,
            relaxed_split_tolerance=True,
            min_holdout_groups=1,
        ),
    )

    for name in ("train", "val", "test"):
        assert first[name]["record_id"].tolist() == second[name]["record_id"].tolist()


def test_default_split_still_reports_guide_mode(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    cfg = make_data_config(tmp_path)
    prepare_splits(df, cfg)

    manifest = json.loads((cfg.splits_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["grouping"]["mode"] == "guide"
    assert manifest["grouping"]["unit"] == "guide_seq"
    assert manifest["grouping"]["n_groups"] == df["guide_id"].nunique()


def test_identical_guide_sequences_never_cross_splits(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=6, records_per_guide=2)
    shared = df.loc[df["guide_id"] == "G000", "guide_seq"].iloc[0]
    mask = df["guide_id"] == "G001"
    df.loc[mask, "guide_seq"] = shared
    df.loc[mask, "target_seq"] = [shared[:19] + base for base in "ACGT"[: int(mask.sum())]]
    df.loc[mask, "mismatches"] = 1

    splits = prepare_splits(
        df, make_data_config(tmp_path, target_identity=None, min_holdout_groups=1)
    )

    location = {guide: name for name, split in splits.items() for guide in split["guide_id"]}
    assert location["G000"] == location["G001"]
    manifest = json.loads((tmp_path / "splits" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["grouping"]["n_groups"] == df["guide_seq"].nunique()


def test_data_config_rejects_invalid_grouping() -> None:
    with pytest.raises(ValueError, match="homology_identity"):
        DataConfig(homology_identity=1.5)
    with pytest.raises(ValueError, match="duplicados"):
        DataConfig(holdout_chromosomes=("chr1", "chr1"))
    with pytest.raises(ValueError, match="vacíos"):
        DataConfig(holdout_chromosomes=("",))


# ---------------------------------------------------------------------------
# Grouped K-fold cross-validation (T-103)
# ---------------------------------------------------------------------------


def test_prepare_folds_creates_k_grouped_folds(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    cfg = make_data_config(tmp_path, folds=5)

    folds = prepare_folds(df, cfg)

    assert set(folds) == set(range(5))
    for fold in folds.values():
        guides = {name: set(fold[name]["guide_id"]) for name in ("train", "val", "test")}
        assert guides["train"] and guides["val"] and guides["test"]
        assert not (guides["train"] & guides["val"])
        assert not (guides["train"] & guides["test"])
        assert not (guides["val"] & guides["test"])
        for split in fold.values():
            assert split["label"].nunique() == 2


def test_prepare_folds_keeps_the_outer_test_fixed(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    folds = prepare_folds(df, make_data_config(tmp_path, folds=5))

    reference = folds[0]["test"]["record_id"].tolist()
    assert all(fold["test"]["record_id"].tolist() == reference for fold in folds.values())


def test_prepare_folds_partitions_the_development_guides(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    folds = prepare_folds(df, make_data_config(tmp_path, folds=5))

    validation = [set(fold["val"]["guide_id"]) for fold in folds.values()]
    union = set().union(*validation)
    assert all(
        not (first & second)
        for index, first in enumerate(validation)
        for second in validation[index + 1 :]
    )
    development = set(df["guide_id"]) - set(folds[0]["test"]["guide_id"])
    assert union == development


def test_prepare_folds_is_deterministic(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    first = prepare_folds(df, make_data_config(tmp_path / "a", folds=5))
    second = prepare_folds(df, make_data_config(tmp_path / "b", folds=5))

    for index in first:
        for name in ("train", "val", "test"):
            assert (
                first[index][name]["record_id"].tolist()
                == second[index][name]["record_id"].tolist()
            )


def test_prepare_folds_writes_fold_manifests(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    cfg = make_data_config(tmp_path, folds=5)
    prepare_folds(df, cfg)

    summary = json.loads((cfg.splits_dir / "folds" / "manifest.json").read_text(encoding="utf-8"))
    assert summary["schema_version"] == 2
    assert summary["protocol"] == "kfold"
    assert summary["k"] == 5
    assert summary["seed"] == cfg.seed
    assert set(summary["folds"]) == {str(index) for index in range(5)}
    for index in range(5):
        fold_dir = cfg.splits_dir / "folds" / f"fold_{index}"
        manifest = json.loads((fold_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["fold"] == index
        assert manifest["schema_version"] == 2
        assert manifest["protocol"] == "kfold"
        assert set(manifest["splits"]) == {"train", "val", "test"}
        for name in ("train", "val", "test"):
            assert (fold_dir / f"{name}.parquet").exists()
            assert len(manifest["splits"][name]["sha256"]) == 64
            assert manifest["splits"][name]["n_groups"] >= 1


def test_prepare_folds_derives_negatives_per_fold(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    cfg = make_data_config(tmp_path, folds=5)

    folds = prepare_folds(
        df,
        cfg,
        negatives=lambda part: build_labeled_dataset(part, NegativePolicy(seed=3)),
    )

    for index, fold in folds.items():
        assert not detect_split_leaks(fold, target_identity=0.9)
        ids = pd.concat([fold[name]["record_id"] for name in ("train", "val", "test")])
        assert ids.is_unique
        manifest = json.loads(
            (cfg.splits_dir / "folds" / f"fold_{index}" / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        assert manifest["negatives"]["enabled"]
        assert manifest["negatives"]["realized_ratio"] > 0
        for name in ("train", "val", "test"):
            assert fold[name]["label"].nunique() == 2


def test_prepare_folds_requires_at_least_two_folds(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)

    with pytest.raises(ValueError, match="k debe ser"):
        prepare_folds(df, make_data_config(tmp_path), k=1)


def test_prepare_folds_keeps_homologous_guides_together(tmp_path: Path) -> None:
    df = _grouped_frame(_homology_sequences())
    cfg = make_data_config(
        tmp_path,
        homology_identity=0.8,
        folds=2,
        relaxed_split_tolerance=True,
        min_holdout_groups=1,
    )

    folds = prepare_folds(df, cfg)

    for fold in folds.values():
        location = {guide: name for name, split in fold.items() for guide in split["guide_id"]}
        assert location["G000"] == location["G001"]


def test_prepare_folds_respects_the_chromosome_holdout(tmp_path: Path) -> None:
    sequences = [
        "ACGTACGTACGTACGTACGT",
        "TTTTACGTACGTACGTACGT",
        "GGGGACGTACGTACGTACGT",
        "CCCCACGTACGTACGTACGT",
        "AAAATTTTGGGGCCCCAAAA",
        "TTTTGGGGCCCCAAAATTTT",
        "GGGGCCCCAAAATTTTGGGG",
        "CCCCAAAATTTTGGGGCCCC",
        "ACACACACACACACACACAC",
        "TGTGTGTGTGTGTGTGTGTG",
    ]
    df = _grouped_frame({f"G{index:03d}": sequence for index, sequence in enumerate(sequences)})
    cfg = make_data_config(
        tmp_path,
        homology_identity=0.95,
        holdout_chromosomes=("chr3",),
        folds=2,
        target_identity=None,
        min_holdout_groups=1,
    )

    folds = prepare_folds(df, cfg)

    for fold in folds.values():
        assert "chr3" in set(fold["test"]["chrom"])
        assert "chr3" not in set(fold["train"]["chrom"])
        assert "chr3" not in set(fold["val"]["chrom"])


# ---------------------------------------------------------------------------
# Cross-split leak detection (T-106)
# ---------------------------------------------------------------------------


def test_prepare_splits_output_has_no_leaks(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    splits = prepare_splits(df, make_data_config(tmp_path))

    assert detect_split_leaks(splits) == ()


def test_leak_detector_finds_shared_guides(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    splits = prepare_splits(df, make_data_config(tmp_path))
    leaked = {name: split.copy() for name, split in splits.items()}
    leaked["train"] = pd.concat([leaked["train"], leaked["val"].iloc[[0]]], ignore_index=True)

    assert any("guide_id" in item for item in detect_split_leaks(leaked))


def test_leak_detector_finds_duplicated_pairs(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)
    splits = prepare_splits(df, make_data_config(tmp_path))
    leaked = {name: split.copy() for name, split in splits.items()}
    leaked["train"] = pd.concat([leaked["train"], leaked["test"].iloc[[0]]], ignore_index=True)

    assert any("duplicado" in item for item in detect_split_leaks(leaked))


def test_leak_detector_finds_chromosome_leaks(tmp_path: Path) -> None:
    df = make_synthetic_df(n_guides=20, records_per_guide=5)  # todas chr1
    splits = prepare_splits(df, make_data_config(tmp_path))

    assert not any("cromosoma" in item for item in detect_split_leaks(splits))
    assert any("cromosoma" in item for item in detect_split_leaks(splits, include_chromosomes=True))


def test_leak_detector_finds_homologous_guides() -> None:
    splits = {
        "train": _frame(_row(record_id="R1", guide_id="G1")),
        "val": _frame(_row(record_id="R2", guide_id="G2")),
        "test": _frame(
            _row(
                record_id="R3",
                guide_id="G3",
                guide_seq="ACGTACGTACGTACGTACGA",
                target_seq="ACGTACGTACGTACGTACGA",
                mismatches=0,
            )
        ),
    }

    leaks = detect_split_leaks(splits, homology_identity=0.8)

    assert any("homología" in item for item in leaks)


def test_leak_detector_finds_near_duplicate_targets() -> None:
    splits = {
        "train": _frame(_row(record_id="R1", guide_id="G1")),
        "val": _frame(
            _row(
                record_id="R2",
                guide_id="G2",
                guide_seq="TTTTTTTTTTTTTTTTTTTT",
                target_seq="ACGTACGTACGTACGTACGG",  # un base distinto del target de train
                mismatches=1,
            )
        ),
        "test": _frame(
            _row(
                record_id="R3",
                guide_id="G3",
                guide_seq="GGGGGGGGGGGGGGGGGGGG",
                target_seq="TTTTTTTTTTTTTTTTTTTT",
                mismatches=20,
            )
        ),
    }

    assert any(
        "target casi duplicado" in item for item in detect_split_leaks(splits, target_identity=0.9)
    )
    assert not any(
        "target casi duplicado" in item for item in detect_split_leaks(splits, target_identity=None)
    )


def test_leak_detector_finds_shared_guide_sequences() -> None:
    splits = {
        "train": _frame(_row(record_id="R1", guide_id="G1")),
        "val": _frame(
            _row(
                record_id="R2",
                guide_id="G2",
                target_seq="ACGTACGTACGTACGTACGG",
                mismatches=1,
            )
        ),
        "test": _frame(
            _row(
                record_id="R3",
                guide_id="G3",
                guide_seq="GGGGGGGGGGGGGGGGGGGG",
                target_seq="GGGGGGGGGGGGGGGGGGGA",
                mismatches=1,
            )
        ),
    }

    leaks = detect_split_leaks(splits)

    assert any("guide_seq compartido" in item for item in leaks)


def test_leak_detector_requires_every_split() -> None:
    with pytest.raises(ValueError, match="Faltan splits"):
        detect_split_leaks({"train": _frame(_row())})
