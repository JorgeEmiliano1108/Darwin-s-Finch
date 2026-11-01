"""Data module for CIRCLE-Seq ingestion, validation and guide-disjoint splits."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase

REQUIRED_COLUMNS: tuple[str, ...] = (
    "record_id",
    "guide_id",
    "guide_seq",
    "target_seq",
    "label",
    "chrom",
    "pos",
    "strand",
    "mismatches",
    "bulge_type",
    "source_assay",
)

_SEQUENCE_ALPHABET = "ACGT"
_GUIDE_LENGTH = 20
_STRANDS = {"+", "-"}
_BULGE_TYPES = {"none", "DNA", "RNA"}
_SOURCE_ASSAY = "CIRCLE-Seq"


@dataclass(frozen=True)
class DataConfig:
    """Configuration for CIRCLE-Seq loading, splitting and tokenization."""

    raw_dir: Path = Path("data/raw/circle_seq")
    file_glob: str = "*"
    processed_path: Path = Path("data/processed/circle_seq.parquet")
    splits_dir: Path = Path("data/splits")
    max_length: int = 128
    batch_size: int = 32
    seed: int = 42
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    num_workers: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_dir", Path(self.raw_dir))
        object.__setattr__(self, "processed_path", Path(self.processed_path))
        object.__setattr__(self, "splits_dir", Path(self.splits_dir))

        if not self.file_glob:
            raise ValueError("file_glob no puede estar vacío")
        if self.max_length <= 0:
            raise ValueError("max_length debe ser mayor que 0")
        if self.batch_size <= 0:
            raise ValueError("batch_size debe ser mayor que 0")
        if self.seed < 0:
            raise ValueError("seed debe ser mayor o igual que 0")
        if self.num_workers < 0:
            raise ValueError("num_workers debe ser mayor o igual que 0")
        if self.train_ratio <= 0 or self.val_ratio <= 0 or self.test_ratio <= 0:
            raise ValueError("train_ratio, val_ratio y test_ratio deben ser mayores que 0")
        if not math.isclose(
            self.train_ratio + self.val_ratio + self.test_ratio,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            raise ValueError("train_ratio + val_ratio + test_ratio debe ser 1.0")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DataConfig":
        """Load the ``data`` section of a YAML config (or the whole document)."""

        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(payload, dict):
            raise ValueError(f"El YAML {path} debe contener un mapeo")

        data = payload.get("data", payload)
        if not isinstance(data, dict):
            raise ValueError(f"La sección 'data' de {path} debe ser un mapeo")

        allowed = {field.name for field in fields(cls)}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Claves desconocidas en {path}: {sorted(unknown)}")

        return cls(**data)


def load_circle_seq(cfg: DataConfig) -> pd.DataFrame:
    """Load, validate and normalize CIRCLE-Seq records to Parquet.

    The raw directory may contain one or more ``.csv``, ``.tsv`` or
    ``.parquet`` files. The exact schema from ARCHITECTURE.md is enforced.
    """

    raw_dir = Path(cfg.raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"No existe el directorio de datos crudos: {raw_dir}")

    files = sorted(path for path in raw_dir.glob(cfg.file_glob) if path.is_file())
    if not files:
        raise FileNotFoundError(
            f"No se encontraron ficheros con patrón '{cfg.file_glob}' en {raw_dir}"
        )

    frames: list[pd.DataFrame] = []
    for path in files:
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            frame = pd.read_parquet(path)
        elif suffix == ".csv":
            frame = pd.read_csv(path)
        elif suffix in {".tsv", ".txt"}:
            frame = pd.read_csv(path, sep="\t")
        else:
            raise ValueError(f"Formato no soportado: {path}")
        frames.append(frame)

    df = pd.concat(frames, ignore_index=True)
    df = _validate_dataframe(df)

    processed_path = Path(cfg.processed_path)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(processed_path, index=False)
    return df


def build_dataloaders(
    df: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    cfg: DataConfig,
) -> dict[str, DataLoader]:
    """Build train/val/test DataLoaders with guide-disjoint splits."""

    df = _validate_dataframe(df)
    splits = _split_by_guide(df, cfg)
    _write_split_artifacts(splits, cfg)

    loaders: dict[str, DataLoader] = {}
    for offset, split_name in enumerate(("train", "val", "test")):
        split_df = splits[split_name]
        sequences = (split_df["guide_seq"] + split_df["target_seq"]).tolist()

        encodings = tokenizer(
            sequences,
            max_length=cfg.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        dataset = _CircleSeqDataset(
            encodings=encodings,
            labels=split_df["label"].to_numpy(),
            guide_ids=split_df["guide_id"].tolist(),
        )

        generator = torch.Generator()
        generator.manual_seed(cfg.seed + offset)

        loaders[split_name] = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=split_name == "train",
            num_workers=cfg.num_workers,
            generator=generator,
            worker_init_fn=_seed_worker,
        )

    return loaders


def _validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df debe ser un pandas.DataFrame")
    if df.empty:
        raise ValueError("El DataFrame está vacío")

    actual = set(df.columns)
    required = set(REQUIRED_COLUMNS)
    missing = sorted(required - actual)
    unexpected = sorted(actual - required)
    if missing or unexpected:
        raise ValueError(
            "Columnas inválidas. "
            f"Faltan: {missing or 'ninguna'}. "
            f"Sobran: {unexpected or 'ninguna'}. "
            f"Se esperan exactamente: {list(REQUIRED_COLUMNS)}"
        )

    out = df.copy()

    for column in ("record_id", "guide_id", "chrom"):
        if out[column].isna().any():
            raise ValueError(f"La columna {column} contiene valores nulos")

    out["record_id"] = out["record_id"].astype(str)
    out["guide_id"] = out["guide_id"].astype(str)
    out["chrom"] = out["chrom"].astype(str)

    if out["record_id"].duplicated().any():
        raise ValueError("record_id debe ser único")

    if (out["guide_id"].str.len() == 0).any():
        raise ValueError("guide_id no puede estar vacío")

    out["guide_seq"] = out["guide_seq"].astype(str).str.upper()
    out["target_seq"] = out["target_seq"].astype(str).str.upper()

    for column in ("guide_seq", "target_seq"):
        valid = out[column].str.fullmatch(rf"[{_SEQUENCE_ALPHABET}]+").fillna(False)
        if not bool(valid.all()):
            bad = out.loc[~valid, column].head(3).tolist()
            raise ValueError(
                f"{column} contiene caracteres fuera de {_SEQUENCE_ALPHABET}: {bad}"
            )

    if (out["guide_seq"].str.len() != _GUIDE_LENGTH).any():
        raise ValueError(f"guide_seq debe tener exactamente {_GUIDE_LENGTH} nt")

    if (out["target_seq"].str.len() != out["guide_seq"].str.len()).any():
        raise ValueError("target_seq debe estar alineado con guide_seq (misma longitud)")

    out["label"] = pd.to_numeric(out["label"], errors="raise")
    if not out["label"].isin([0, 1]).all():
        raise ValueError("label debe ser 0 o 1")
    out["label"] = out["label"].astype("int8")

    out["mismatches"] = pd.to_numeric(out["mismatches"], errors="raise")
    if (out["mismatches"] < 0).any():
        raise ValueError("mismatches no puede ser negativo")
    out["mismatches"] = out["mismatches"].astype("int16")

    observed_mismatches = np.array(
        [
            sum(guide_nt != target_nt for guide_nt, target_nt in zip(guide, target))
            for guide, target in zip(out["guide_seq"], out["target_seq"])
        ],
        dtype=np.int16,
    )
    if not np.array_equal(out["mismatches"].to_numpy(), observed_mismatches):
        raise ValueError("mismatches no coincide con las diferencias guide_seq/target_seq")

    out["pos"] = pd.to_numeric(out["pos"], errors="raise")
    if (out["pos"] < 0).any():
        raise ValueError("pos no puede ser negativo")
    out["pos"] = out["pos"].astype("int64")

    out["strand"] = out["strand"].astype(str)
    if not out["strand"].isin(_STRANDS).all():
        raise ValueError(f"strand debe ser uno de {sorted(_STRANDS)}")

    out["bulge_type"] = out["bulge_type"].astype(str)
    if not out["bulge_type"].isin(_BULGE_TYPES).all():
        raise ValueError(f"bulge_type debe ser uno de {sorted(_BULGE_TYPES)}")

    out["source_assay"] = out["source_assay"].astype(str)
    if not out["source_assay"].eq(_SOURCE_ASSAY).all():
        raise ValueError(f"source_assay debe ser '{_SOURCE_ASSAY}'")

    if out.duplicated(subset=["guide_seq", "target_seq"]).any():
        raise ValueError("Existen pares (guide_seq, target_seq) duplicados")

    return out.loc[:, REQUIRED_COLUMNS].reset_index(drop=True)


def _split_by_guide(df: pd.DataFrame, cfg: DataConfig) -> dict[str, pd.DataFrame]:
    groups = df["guide_id"].to_numpy()
    n_guides = int(df["guide_id"].nunique())
    if n_guides < 3:
        raise ValueError(
            "Se necesitan al menos 3 guide_id distintos para crear train/val/test"
        )

    first = GroupShuffleSplit(
        n_splits=1,
        train_size=cfg.train_ratio,
        random_state=cfg.seed,
    )
    train_idx, rest_idx = next(first.split(df, groups=groups))

    rest_df = df.iloc[rest_idx]
    if rest_df["guide_id"].nunique() < 2:
        raise ValueError(
            "Se necesitan más guide_id para crear val y test disjuntos"
        )

    val_fraction = cfg.val_ratio / (cfg.val_ratio + cfg.test_ratio)
    second = GroupShuffleSplit(
        n_splits=1,
        train_size=val_fraction,
        random_state=cfg.seed + 1,
    )
    val_rel_idx, test_rel_idx = next(
        second.split(rest_df, groups=rest_df["guide_id"].to_numpy())
    )

    val_idx = rest_idx[val_rel_idx]
    test_idx = rest_idx[test_rel_idx]

    splits = {
        "train": df.iloc[train_idx].reset_index(drop=True),
        "val": df.iloc[val_idx].reset_index(drop=True),
        "test": df.iloc[test_idx].reset_index(drop=True),
    }

    for name, split_df in splits.items():
        if split_df.empty:
            raise ValueError(f"El split {name} quedó vacío; revisa ratios y guide_id")
        if split_df["label"].nunique() < 2:
            raise ValueError(
                f"El split {name} no contiene ambas clases; no se puede estratificar"
            )

    train_guides = set(splits["train"]["guide_id"])
    val_guides = set(splits["val"]["guide_id"])
    test_guides = set(splits["test"]["guide_id"])

    if train_guides & val_guides or train_guides & test_guides or val_guides & test_guides:
        raise RuntimeError("Fuga de guide_id entre splits")

    if train_guides | val_guides | test_guides != set(df["guide_id"]):
        raise RuntimeError("Los splits no cubren todos los guide_id")

    return splits


def _write_split_artifacts(
    splits: dict[str, pd.DataFrame],
    cfg: DataConfig,
) -> None:
    splits_dir = Path(cfg.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "seed": cfg.seed,
        "ratios": {
            "train": cfg.train_ratio,
            "val": cfg.val_ratio,
            "test": cfg.test_ratio,
        },
        "splits": {},
    }

    for name, split_df in splits.items():
        path = splits_dir / f"{name}.parquet"
        split_df.to_parquet(path, index=False)
        manifest["splits"][name] = {
            "n_records": int(len(split_df)),
            "n_guides": int(split_df["guide_id"].nunique()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    manifest_path = splits_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


class _CircleSeqDataset(Dataset):
    def __init__(self, encodings: Any, labels: np.ndarray, guide_ids: list[str]) -> None:
        self.encodings = {
            key: torch.as_tensor(value) for key, value in dict(encodings).items()
        }
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.guide_ids = list(guide_ids)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.labels[index]
        item["guide_id"] = self.guide_ids[index]
        return item


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
