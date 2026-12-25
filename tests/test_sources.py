"""Contract tests for the CIRCLE-Seq source adapters (T-101 / R2)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from darwin_ann.data import REQUIRED_COLUMNS, validate_circle_seq
from darwin_ann.sources import (
    CircleSeqSupplementarySource,
    NegativePolicy,
    Yan2020BenchmarkSource,
    build_labeled_dataset,
    generate_negatives,
    normalize_circle_seq_table,
    normalize_yan2020_table,
)
from tests.support import make_synthetic_df

GUIDE = "ACGTACGTACGTACGTACGT"


def _table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Chromosome": 12,
                "Start": 1000,
                "End": 1022,
                "Summary": "12:1000-1022",
                "Read": 50,
                "Strand": "+",
                "Off-target Sequence": "ACGTACGTACGTACGTACGAAGG",
                "Distance": 1,
                "Length": 23,
                "Targetsite": "Site_1",
                "Cell": "HEK293",
                "TargetSequence": GUIDE + "NGG",
            },
            {
                "Chromosome": "X",
                "Start": 2000,
                "End": 2022,
                "Summary": "X:2000-2022",
                "Read": 20,
                "Strand": "-",
                "Off-target Sequence": "ACGTACGTAC-TACGTACGTAGG",
                "Distance": 2,
                "Length": 22,
                "Targetsite": "Site_1",
                "Cell": "HEK293",
                "TargetSequence": GUIDE + "NGG",
            },
            {
                "Chromosome": 1,
                "Start": 3000,
                "End": 3022,
                "Summary": "1:3000-3022",
                "Read": 99,
                "Strand": "+",
                "Off-target Sequence": GUIDE + "AGG",
                "Distance": 0,
                "Length": 23,
                "Targetsite": "Site_1",
                "Cell": "HEK293",
                "TargetSequence": GUIDE + "NGG",
            },
        ]
    )


def test_normalization_maps_to_the_required_columns() -> None:
    normalized = normalize_circle_seq_table(_table())

    assert list(normalized.columns) == list(REQUIRED_COLUMNS)
    assert len(normalized) == 2
    assert normalized["record_id"].is_unique
    assert set(normalized["label"]) == {1}
    assert set(normalized["source_assay"]) == {"CIRCLE-Seq"}
    assert normalized["guide_seq"].str.len().eq(20).all()
    assert normalized["target_seq"].str.len().eq(20).all()


def test_normalization_preserves_real_coordinates_and_bulges() -> None:
    normalized = normalize_circle_seq_table(_table())

    assert normalized["chrom"].tolist() == ["chr12", "chrX"]
    assert normalized["pos"].tolist() == [1000, 2000]
    assert normalized["strand"].tolist() == ["+", "-"]
    assert normalized["bulge_type"].tolist() == ["none", "DNA"]
    assert normalized["guide_id"].tolist() == ["Site_1:HEK293", "Site_1:HEK293"]


def test_normalization_recomputes_mismatches_instead_of_trusting_distance() -> None:
    normalized = normalize_circle_seq_table(_table())

    # The second row reports Distance=2 but the gap is a bulge, not a mismatch.
    assert normalized["mismatches"].tolist() == [1, 0]


def test_normalized_frame_satisfies_the_project_contract() -> None:
    normalized = normalize_circle_seq_table(_table())

    validated = validate_circle_seq(normalized)

    assert len(validated) == len(normalized)


def test_on_target_rows_can_be_kept_explicitly() -> None:
    normalized = normalize_circle_seq_table(_table(), exclude_on_target=False)

    assert len(normalized) == 3


def _nar_table() -> pd.DataFrame:
    guide = GUIDE + "AGG"
    positive = GUIDE[:19] + "A"
    return pd.DataFrame(
        [
            {
                "gRNA": guide,
                "OTS": positive + "AGG",
                "Chr": "chr1",
                "Strand": "+",
                "Start": 100,
                "Mismatch": 1,
                "Cell": "HEK293",
                "Label": 1,
            },
            {
                "gRNA": guide,
                "OTS": positive + "AGG",
                "Chr": "chr1",
                "Strand": "+",
                "Start": 100,
                "Mismatch": 1,
                "Cell": "K562",
                "Label": 0,
            },
            {
                "gRNA": guide,
                "OTS": GUIDE + "AGG",
                "Chr": "chr2",
                "Strand": "-",
                "Start": 200,
                "Mismatch": 0,
                "Cell": "HEK293",
                "Label": 0,
            },
        ]
    )


def test_yan2020_normalization_trims_the_pam_and_satisfies_the_contract() -> None:
    normalized = normalize_yan2020_table(_nar_table())

    assert list(normalized.columns) == list(REQUIRED_COLUMNS)
    assert len(normalized) == 2
    assert normalized["record_id"].is_unique
    assert set(normalized["source_assay"]) == {"Yan2020-benchmark"}
    assert normalized["guide_seq"].str.len().eq(20).all()
    assert normalized["target_seq"].str.len().eq(20).all()
    assert validate_circle_seq(normalized).equals(normalized)


def _yan2020_positive_row(normalized: pd.DataFrame) -> pd.Series:
    return normalized[normalized["label"] == 1].iloc[0]


def test_yan2020_collapses_duplicate_pairs_keeping_any_positive_and_all_cells() -> None:
    normalized = normalize_yan2020_table(_nar_table())

    row = _yan2020_positive_row(normalized)
    assert row["label"] == 1  # un positivo en cualquier célula prevalece
    assert row["guide_id"] == f"{GUIDE}:HEK293+K562"


def test_yan2020_record_ids_are_stable_across_input_order() -> None:
    first = normalize_yan2020_table(_nar_table())
    second = normalize_yan2020_table(_nar_table().sample(frac=1.0, random_state=3))

    assert first["record_id"].tolist() == second["record_id"].tolist()
    assert first["target_seq"].tolist() == second["target_seq"].tolist()


def test_yan2020_rejects_sequences_that_are_not_guide_plus_pam() -> None:
    table = _nar_table()
    table.loc[0, "gRNA"] = "ACGT"

    with pytest.raises(ValueError, match="debe medir"):
        normalize_yan2020_table(table)


def test_yan2020_source_reads_a_csv(tmp_path: Path) -> None:
    path = tmp_path / "table.csv"
    _nar_table().to_csv(path, index=False)

    normalized = Yan2020BenchmarkSource().read(path)

    assert len(normalized) == 2


def test_source_adapter_reads_an_excel_file(tmp_path: Path) -> None:
    path = tmp_path / "table.xlsx"
    _table().to_excel(path, sheet_name="circleSeq", index=False)

    source = CircleSeqSupplementarySource()
    normalized = source.read(path)

    assert source.name == "tsai-2017-supplementary-table-2"
    assert len(normalized) == 2


def test_normalization_rejects_missing_columns() -> None:
    with pytest.raises(ValueError, match="Faltan columnas"):
        normalize_circle_seq_table(pd.DataFrame([{"Chromosome": 1}]))


def test_normalization_rejects_a_table_with_only_on_target() -> None:
    table = _table()
    table["Distance"] = 0

    with pytest.raises(ValueError, match="on-target"):
        normalize_circle_seq_table(table)


def test_duplicate_aligned_pairs_are_collapsed() -> None:
    table = _table()
    duplicate = table.iloc[[0]].copy()
    duplicate["Start"] = 9999
    table = pd.concat([table, duplicate], ignore_index=True)

    normalized = normalize_circle_seq_table(table)

    assert len(normalized) == 2
    assert normalized["record_id"].is_unique
    assert normalized["pos"].tolist() == [1000, 2000]


# ---------------------------------------------------------------------------
# Negative-class policy (T-105)
# ---------------------------------------------------------------------------


def _positives() -> pd.DataFrame:
    frame = make_synthetic_df(n_guides=6, records_per_guide=5, seed=2)
    return frame[frame["label"] == 1].reset_index(drop=True)


def test_cross_guide_negatives_are_labeled_and_do_not_collide() -> None:
    positives = _positives()

    negatives = generate_negatives(positives, NegativePolicy(seed=1))

    assert set(negatives["label"]) == {0}
    assert negatives["record_id"].is_unique
    assert set(negatives["guide_id"]) <= set(positives["guide_id"])
    positive_pairs = set(map(tuple, positives[["guide_seq", "target_seq"]].to_numpy()))
    negative_pairs = set(map(tuple, negatives[["guide_seq", "target_seq"]].to_numpy()))
    assert not (positive_pairs & negative_pairs)


def test_cross_guide_negatives_keep_donor_coordinates() -> None:
    positives = _positives()

    negatives = generate_negatives(positives, NegativePolicy(seed=3))

    donor_coordinates = set(map(tuple, positives[["chrom", "pos", "strand"]].to_numpy()))
    negative_coordinates = set(map(tuple, negatives[["chrom", "pos", "strand"]].to_numpy()))
    assert negative_coordinates <= donor_coordinates


def test_labeled_dataset_validates_with_both_classes() -> None:
    positives = _positives()

    combined = build_labeled_dataset(positives, NegativePolicy(ratio=1.0, seed=0))

    assert set(combined["label"]) == {0, 1}
    assert len(combined) > len(positives)


def test_negative_generation_is_deterministic() -> None:
    positives = _positives()

    first = generate_negatives(positives, NegativePolicy(seed=5))
    second = generate_negatives(positives, NegativePolicy(seed=5))

    assert first.equals(second)


def test_negative_ratio_controls_the_count() -> None:
    positives = _positives()

    half = generate_negatives(positives, NegativePolicy(ratio=0.5, seed=0))
    full = generate_negatives(positives, NegativePolicy(ratio=1.0, seed=0))

    assert len(half) < len(full)


def test_shuffle_preserves_base_composition() -> None:
    positives = _positives()

    negatives = generate_negatives(positives, NegativePolicy(strategy="shuffle", seed=0))

    by_coordinate = {
        (row.chrom, row.pos, row.strand): row.target_seq for row in positives.itertuples()
    }
    for row in negatives.itertuples():
        source = by_coordinate[(row.chrom, row.pos, row.strand)]
        assert sorted(row.target_seq) == sorted(source)


def _mixed_bulge_positives() -> pd.DataFrame:
    positives = _positives()
    guide_ids = sorted(positives["guide_id"].unique())
    rows = pd.concat(
        [
            positives[positives["guide_id"] == guide_ids[0]].iloc[[0]],
            positives[positives["guide_id"] == guide_ids[1]].iloc[[0]],
        ],
        ignore_index=True,
    )
    rows["guide_id"] = ["G_PLAIN", "G_OTHER"]
    rows["record_id"] = ["P-0", "O-0"]
    gapped = rows.iloc[[0]].copy()
    gapped["record_id"] = "GAP-0"
    gapped["guide_id"] = "G_GAP"
    gapped["guide_seq"] = GUIDE
    gapped["target_seq"] = GUIDE[:10] + "-" + GUIDE[11:]
    gapped["bulge_type"] = "DNA"
    gapped["mismatches"] = 0
    return pd.concat([rows, gapped], ignore_index=True)


@pytest.mark.parametrize("strategy", ["cross_guide", "shuffle"])
def test_negatives_never_inherit_a_donor_gap(strategy: str) -> None:
    combined = build_labeled_dataset(
        _mixed_bulge_positives(),
        NegativePolicy(strategy=strategy, seed=0),
    )

    negatives = combined[combined["label"] == 0]
    assert not negatives.empty
    assert not negatives["target_seq"].str.contains("-").any()
    assert (negatives["guide_seq"].str.len() == negatives["target_seq"].str.len()).all()


def test_negative_policy_validates_its_fields() -> None:
    with pytest.raises(ValueError, match="strategy"):
        NegativePolicy(strategy="otra")
    with pytest.raises(ValueError, match="ratio"):
        NegativePolicy(ratio=0.0)
    with pytest.raises(ValueError, match="seed"):
        NegativePolicy(seed=-1)
    with pytest.raises(ValueError, match="mutations"):
        NegativePolicy(mutations=-1)


# ---------------------------------------------------------------------------
# CIRCLE-seq pipeline output (tsailab circleseq / GSE228569 format)
# ---------------------------------------------------------------------------


def test_normalize_circle_seq_pipeline_maps_required_columns() -> None:
    from darwin_ann.sources import normalize_circle_seq_pipeline

    normalized = normalize_circle_seq_pipeline(_pipeline_table())

    assert list(normalized.columns) == list(REQUIRED_COLUMNS)
    assert len(normalized) == 2
    assert normalized["record_id"].is_unique
    assert set(normalized["label"]) == {1}
    assert set(normalized["source_assay"]) == {"CIRCLE-Seq"}
    assert normalized["guide_seq"].tolist() == ["AGATATTTGCATTGAGATAG", "AGATATTTGCATTGAGATAG"]
    assert normalized["target_seq"].tolist() == ["ATATATATGCATTGGGATAT", "ATATATTT-CATTGGGATAT"]
    assert normalized["bulge_type"].tolist() == ["none", "DNA"]
    # recomputed from sequences (gaps ignored), not the pipeline's substitution count
    assert normalized["mismatches"].tolist() == [4, 3]
    assert normalized["chrom"].tolist() == ["chr10", "chr10"]
    assert normalized["pos"].tolist() == [104357712, 120758565]
    assert normalized["strand"].tolist() == ["-", "-"]
    validate_circle_seq(normalized)


def test_normalize_circle_seq_pipeline_real_gse228569() -> None:
    from darwin_ann.sources import normalize_circle_seq_pipeline

    path = (
        Path(__file__).resolve().parents[1]
        / "data/raw/circle_seq_gse228569/GSM7124235_CIRCLEseq_175_identified_matched.txt.gz"
    )
    if not path.exists():
        pytest.skip("local GSE228569 fixture not present")
    raw = pd.read_csv(path, sep="\t")
    normalized = normalize_circle_seq_pipeline(raw)

    assert list(normalized.columns) == list(REQUIRED_COLUMNS)
    # 683 pipeline rows collapse to 670 unique (guide_seq,target_seq) pairs;
    # duplicate loci are removed to satisfy the project contract.
    assert len(normalized) == 670
    assert normalized["record_id"].is_unique
    assert set(normalized["label"]) == {1}
    assert set(normalized["source_assay"]) == {"CIRCLE-Seq"}
    assert set(normalized["guide_id"]) == {"CIRCLEseq_175"}
    # guide_seq is the aligned guide; RNA-bulge rows carry a gap (20 non-gap bases).
    ungapped_guide = normalized["guide_seq"].str.replace("-", "", regex=False)
    assert ungapped_guide.str.len().eq(20).all()
    # canonical (ungapped) guide is the same site
    assert set(ungapped_guide) == {"AGATATTTGCATTGAGATAG"}
    # no PAM leakage
    assert not ungapped_guide.str.endswith("NG").any()
    # protospacer alignment width is 20 chars (or 21 when an RNA bulge gap is present)
    ungapped_target = normalized["target_seq"].str.replace("-", "", regex=False)
    assert ungapped_target.str.len().ge(19).all()
    validated = validate_circle_seq(normalized)
    assert len(validated) == 670


def _pipeline_table() -> pd.DataFrame:
    # Mirrors the real GSE228569 identified_matched.txt layout.
    return pd.DataFrame(
        [
            {
                "Chromosome": "chr10",
                "Start": 104357712,
                "End": 104357734,
                "Genomic Coordinate": "chr10:104357712-104357734",
                "Nuclease_Read_Count": 8,
                "Strand": "-",
                "Control_Read_Count": 0.0,
                "Site_Sequence": "ATATATATGCATTGGGATATAT",
                "Site_Substitution_Number": 5,
                "Site_Sequence_Gaps_Allowed": "",
                "File_Name": "CIRCLEseq_175.bam",
                "Cell": "CIRCLEseq_175",
                "Target_site": "CIRCLEseq_175",
                "Full_Name": "CIRCLEseq_175_CIRCLEseq_175_chr10:104357712-104357734_8",
                "Target_Sequence": "AGATATTTGCATTGAGATAGNG",
                "Realigned_Target_Sequence": "none",
            },
            {
                # DNA bulge: gap in target (Site_Sequence_Gaps_Allowed carries alignment)
                "Chromosome": "chr10",
                "Start": 120758565,
                "End": 120758586,
                "Genomic Coordinate": "chr10:120758565-120758586",
                "Nuclease_Read_Count": 26,
                "Strand": "-",
                "Control_Read_Count": 0.0,
                "Site_Sequence": "",
                "Site_Substitution_Number": "",
                "Site_Sequence_Gaps_Allowed": "ATATATTT-CATTGGGATATTG",
                "File_Name": "CIRCLEseq_175.bam",
                "Cell": "CIRCLEseq_175",
                "Target_site": "CIRCLEseq_175",
                "Full_Name": "CIRCLEseq_175_CIRCLEseq_175_chr10:120758565-120758586_26",
                "Target_Sequence": "AGATATTTGCATTGAGATAGNG",
                "Realigned_Target_Sequence": "AGATATTTGCATTGAGATAGNG",
            },
        ]
    )


def test_cross_guide_requires_two_guides() -> None:
    positives = _positives()
    single = positives[positives["guide_id"] == positives["guide_id"].iloc[0]]

    with pytest.raises(ValueError, match="dos secuencias de guía"):
        generate_negatives(single, NegativePolicy())


def _shared_sequence_positives() -> pd.DataFrame:
    """Two guide ids with the same sequence, one id with a different sequence."""

    other = "TTTTACGTACGTACGTACGT"
    specs = [
        ("G_A", GUIDE, "chr1", 100, 4),
        ("G_B", GUIDE, "chr2", 200, 4),
        ("G_C", other, "chr3", 300, 10),
    ]
    rows: list[dict[str, object]] = []
    for guide_id, sequence, chrom, start, records in specs:
        for record in range(records):
            position = record % 20
            target = list(sequence)
            target[position] = next(base for base in "ACGT" if base != target[position])
            rows.append(
                {
                    "record_id": f"{guide_id}-{record:02d}",
                    "guide_id": guide_id,
                    "guide_seq": sequence,
                    "target_seq": "".join(target),
                    "label": 1,
                    "chrom": chrom,
                    "pos": start + record,
                    "strand": "+",
                    "mismatches": 1,
                    "bulge_type": "none",
                    "source_assay": "CIRCLE-Seq",
                }
            )
    return pd.DataFrame(rows, columns=list(REQUIRED_COLUMNS))


def test_cross_guide_donors_never_share_the_recipient_guide_sequence() -> None:
    positives = _shared_sequence_positives()

    negatives = generate_negatives(positives, NegativePolicy(seed=0))

    shared_ids = {"G_A", "G_B"}
    shared_coordinates = set(
        map(
            tuple,
            positives[positives["guide_id"].isin(shared_ids)][
                ["chrom", "pos", "strand"]
            ].to_numpy(),
        )
    )
    for guide_id in sorted(shared_ids):
        coordinates = set(
            map(
                tuple,
                negatives[negatives["guide_id"] == guide_id][["chrom", "pos", "strand"]].to_numpy(),
            )
        )
        assert coordinates
        assert coordinates.isdisjoint(shared_coordinates)


def test_cross_guide_requires_two_unique_guide_sequences() -> None:
    positives = _shared_sequence_positives()
    same_sequence = positives[positives["guide_id"].isin({"G_A", "G_B"})]

    with pytest.raises(ValueError, match="dos secuencias de guía"):
        generate_negatives(same_sequence, NegativePolicy())


def test_negative_ids_are_content_addressed_and_partition_independent() -> None:
    positives = _positives()
    guide_ids = sorted(positives["guide_id"].unique())
    first_partition = positives[positives["guide_id"].isin(guide_ids[:3])]
    second_partition = positives[positives["guide_id"].isin(guide_ids[3:])]

    first = generate_negatives(first_partition, NegativePolicy(seed=7))
    second = generate_negatives(second_partition, NegativePolicy(seed=7))
    repeated = generate_negatives(first_partition, NegativePolicy(seed=7))

    assert first["record_id"].is_unique
    assert all(record_id.startswith("NEG-") for record_id in first["record_id"])
    assert first["record_id"].tolist() == repeated["record_id"].tolist()
    assert set(first["record_id"]).isdisjoint(set(second["record_id"]))
