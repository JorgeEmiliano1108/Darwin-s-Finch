"""Shared test helpers for the Darwin-ANN test suite."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pandas as pd
from torch.utils.data import DataLoader

from darwin_ann.config import DataConfig, ModelConfig
from darwin_ann.data import (
    REQUIRED_COLUMNS,
    build_dataloaders,
    prepare_splits,
)
from darwin_ann.tokenization import build_tokenizer

__all__ = [
    "encode",
    "make_data_config",
    "make_loaders",
    "make_synthetic_df",
]


def encode(tokenizer: Any, sequences: list[str], *, max_length: int = 32) -> dict[str, Any]:
    """Tokenize synthetic sequences the way the data pipeline does."""

    return tokenizer(
        sequences,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )


def make_synthetic_df(
    n_guides: int = 20,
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
        "max_length": 32,
        "seed": 7,
    }
    values.update(overrides)
    return DataConfig(**values)  # type: ignore[arg-type]


def make_loaders(
    tmp_path: Path,
    n_guides: int = 20,
    records_per_guide: int = 5,
    tokenizer: Any = None,
    **overrides: object,
) -> dict[str, DataLoader]:
    df = make_synthetic_df(
        n_guides=n_guides,
        records_per_guide=records_per_guide,
    )
    cfg = make_data_config(tmp_path, **overrides)
    splits = prepare_splits(df, cfg)
    if tokenizer is None:
        tokenizer = build_tokenizer(ModelConfig(), local_files_only=True)
    return build_dataloaders(splits, tokenizer, cfg)
