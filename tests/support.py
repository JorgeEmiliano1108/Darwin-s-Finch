"""Shared test helpers for the Darwin-ANN test suite."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from darwin_ann.config import DataConfig
from darwin_ann.data import (
    REQUIRED_COLUMNS,
    build_dataloaders,
    prepare_splits,
)


class CharTokenizer:
    """Minimal deterministic tokenizer that satisfies the DataLoader contract."""

    def __call__(
        self,
        sequences: str | list[str],
        max_length: int = 128,
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        assert max_length == 128
        assert padding == "max_length"
        assert truncation is True
        assert return_tensors == "pt"

        if isinstance(sequences, str):
            sequences = [sequences]

        vocab = {"A": 1, "C": 2, "G": 3, "T": 4, "-": 5}
        rows: list[list[int]] = []
        for sequence in sequences:
            sequence = sequence[:max_length]
            row = [vocab[base] for base in sequence]
            row.extend([0] * (max_length - len(row)))
            rows.append(row)

        input_ids = torch.tensor(rows, dtype=torch.long)
        attention_mask = (input_ids != 0).long()
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def make_synthetic_df(
    n_guides: int = 12,
    records_per_guide: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: list[dict[str, object]] = []
    used_guides: set[str] = set()

    for guide_index in range(n_guides):
        while True:
            guide = "".join(rng.choice("ACGT") for _ in range(20))
            if guide not in used_guides:
                used_guides.add(guide)
                break

        for record_index in range(records_per_guide):
            target = list(guide)
            position = record_index % 20
            original = target[position]
            target[position] = rng.choice([base for base in "ACGT" if base != original])
            target_seq = "".join(target)
            mismatches = sum(
                guide_base != target_base
                for guide_base, target_base in zip(guide, target_seq, strict=True)
            )

            rows.append(
                {
                    "record_id": f"R{guide_index:03d}_{record_index:02d}",
                    "guide_id": f"G{guide_index:03d}",
                    "guide_seq": guide,
                    "target_seq": target_seq,
                    "label": record_index % 2,
                    "chrom": "chr1",
                    "pos": 1000 + guide_index * 100 + record_index,
                    "strand": "+",
                    "mismatches": mismatches,
                    "bulge_type": "none",
                    "source_assay": "CIRCLE-Seq",
                }
            )

    return pd.DataFrame(rows, columns=list(REQUIRED_COLUMNS))


def make_data_config(tmp_path: Path, **overrides: object) -> DataConfig:
    values: dict[str, object] = {
        "raw_dir": tmp_path / "raw",
        "file_glob": "*.csv",
        "processed_path": tmp_path / "processed" / "circle_seq.parquet",
        "splits_dir": tmp_path / "splits",
        "batch_size": 4,
        "seed": 7,
    }
    values.update(overrides)
    return DataConfig(**values)  # type: ignore[arg-type]


def make_loaders(
    tmp_path: Path,
    n_guides: int = 12,
    records_per_guide: int = 5,
    **overrides: object,
) -> dict[str, DataLoader]:
    df = make_synthetic_df(
        n_guides=n_guides,
        records_per_guide=records_per_guide,
    )
    cfg = make_data_config(tmp_path, **overrides)
    splits = prepare_splits(df, cfg)
    return build_dataloaders(splits, CharTokenizer(), cfg)
