"""CIRCLE-Seq ingestion, validation, guide-disjoint splits and DataLoaders.

The module is split into four explicit steps:

- :func:`load_circle_seq` reads raw files, validates them and writes the
  normalized Parquet once.
- :func:`prepare_splits` assigns whole guides to train/val/test, checks the
  ratio tolerance and writes splits plus their manifest once.
- :func:`load_splits` reads splits back and verifies the manifest hashes.
- :func:`build_dataloaders` only tokenizes: it never computes or writes splits.

Bulges use aligned gaps (ADR-0006): a gap in ``target_seq`` is a DNA bulge, a
gap in ``guide_seq`` is an RNA bulge, and ``mismatches`` ignores gaps.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase

from darwin_ann.artifacts import (
    sha256_bytes,
    sha256_file,
    write_once_json,
    write_once_parquet,
)
from darwin_ann.config import DataConfig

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

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")

_SEQUENCE_ALPHABET = frozenset("ACGT-")
_STRANDS = frozenset({"+", "-"})
_BULGE_TYPES = frozenset({"none", "DNA", "RNA"})
_SOURCE_ASSAY = "CIRCLE-Seq"
_GUIDE_NON_GAP_LENGTH = 20
_SPLIT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class GuideStats:
    """Record and positive counts for a single guide."""

    guide_id: str
    n_records: int
    n_positive: int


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

    df = validate_circle_seq(pd.concat(frames, ignore_index=True))
    write_once_parquet(cfg.processed_path, df)
    return df


def validate_circle_seq(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a CIRCLE-Seq frame without writing anything."""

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

    for column in ("guide_seq", "target_seq"):
        values = out[column].astype(str).str.upper()
        invalid = ~values.str.fullmatch(r"[ACGT-]+").fillna(False)
        if bool(invalid.any()):
            bad = values[invalid].head(3).tolist()
            raise ValueError(
                f"{column} contiene caracteres fuera de ACGT- (usa '-' para gaps): {bad}"
            )
        out[column] = values

    guide_gaps = out["guide_seq"].str.count("-")
    target_gaps = out["target_seq"].str.count("-")
    aligned_length = out["guide_seq"].str.len()

    if (aligned_length != out["target_seq"].str.len()).any():
        raise ValueError("target_seq debe estar alineado con guide_seq (misma longitud)")

    guide_bases = aligned_length - guide_gaps
    if (guide_bases != _GUIDE_NON_GAP_LENGTH).any():
        raise ValueError(f"guide_seq debe tener exactamente {_GUIDE_NON_GAP_LENGTH} nt sin gaps")

    both_gaps = out["guide_seq"].str.contains("-", regex=False) & out["target_seq"].str.contains(
        "-", regex=False
    )
    if bool(both_gaps.any()):
        raise ValueError("Un registro no puede tener gaps en guide_seq y target_seq a la vez")

    expected_bulge = pd.Series("none", index=out.index, dtype="object")
    expected_bulge = expected_bulge.mask(guide_gaps > 0, "RNA")
    expected_bulge = expected_bulge.mask(target_gaps > 0, "DNA")
    out["bulge_type"] = out["bulge_type"].astype(str)
    mismatch_bulge = out["bulge_type"] != expected_bulge
    if bool(mismatch_bulge.any()):
        examples = out.loc[mismatch_bulge, ["record_id", "bulge_type"]].head(3)
        raise ValueError(
            "bulge_type no coincide con los gaps de la alineación "
            f"(gap en target_seq=DNA, gap en guide_seq=RNA): {examples.to_dict('records')}"
        )

    out["label"] = pd.to_numeric(out["label"], errors="raise")
    if not out["label"].isin([0, 1]).all():
        raise ValueError("label debe ser 0 o 1")
    out["label"] = out["label"].astype("int8")

    out["mismatches"] = pd.to_numeric(out["mismatches"], errors="raise")
    if (out["mismatches"] < 0).any():
        raise ValueError("mismatches no puede ser negativo")
    out["mismatches"] = out["mismatches"].astype("int16")

    observed = _observed_mismatches(out["guide_seq"], out["target_seq"])
    if not np.array_equal(out["mismatches"].to_numpy(), observed):
        raise ValueError("mismatches no coincide con las diferencias guide_seq/target_seq")

    out["pos"] = pd.to_numeric(out["pos"], errors="raise")
    if (out["pos"] < 1).any():
        raise ValueError("pos debe ser 1-based (>= 1)")
    out["pos"] = out["pos"].astype("int64")

    out["strand"] = out["strand"].astype(str)
    if not out["strand"].isin(_STRANDS).all():
        raise ValueError(f"strand debe ser uno de {sorted(_STRANDS)}")

    if not out["bulge_type"].isin(_BULGE_TYPES).all():
        raise ValueError(f"bulge_type debe ser uno de {sorted(_BULGE_TYPES)}")

    out["source_assay"] = out["source_assay"].astype(str)
    if not out["source_assay"].eq(_SOURCE_ASSAY).all():
        raise ValueError(f"source_assay debe ser '{_SOURCE_ASSAY}'")

    if out.duplicated(subset=["guide_seq", "target_seq"]).any():
        raise ValueError("Existen pares (guide_seq, target_seq) duplicados")

    return out.loc[:, list(REQUIRED_COLUMNS)].reset_index(drop=True)


def _observed_mismatches(guide: pd.Series, target: pd.Series) -> np.ndarray:
    """Count differing aligned positions, ignoring gaps, vectorized.

    Aligned lengths can differ between records (DNA and RNA bulges have
    different widths), so sequences are packed into a padded character matrix.
    """

    width = max(guide.str.len().max(), target.str.len().max())
    guide_chars = _char_matrix(guide, width)
    target_chars = _char_matrix(target, width)
    comparable = (guide_chars != "-") & (target_chars != "-") & (guide_chars != "")
    return ((guide_chars != target_chars) & comparable).sum(axis=1).astype("int16")


def _char_matrix(values: pd.Series, width: int) -> np.ndarray:
    matrix = np.full((len(values), width), "", dtype="U1")
    for row, value in enumerate(values):
        matrix[row, : len(value)] = list(value)
    return matrix


def prepare_splits(df: pd.DataFrame, cfg: DataConfig) -> dict[str, pd.DataFrame]:
    """Assign whole guides to train/val/test and write the split artifacts once."""

    validated = validate_circle_seq(df)
    splits, tolerance, largest_share = _assign_splits(validated, cfg)
    _check_split_contract(validated, splits, cfg, tolerance=tolerance, largest_share=largest_share)
    _write_split_artifacts(validated, splits, cfg, tolerance=tolerance, largest_share=largest_share)
    return splits


def _guide_stats(df: pd.DataFrame) -> list[GuideStats]:
    grouped = df.groupby("guide_id", sort=True)["label"].agg(["size", "sum"])
    return [
        GuideStats(guide_id=str(guide_id), n_records=int(row["size"]), n_positive=int(row["sum"]))
        for guide_id, row in grouped.iterrows()
    ]


def _assign_splits(
    df: pd.DataFrame,
    cfg: DataConfig,
) -> tuple[dict[str, pd.DataFrame], float, float]:
    stats = _guide_stats(df)
    if len(stats) < len(SPLIT_NAMES):
        raise ValueError(
            f"Se necesitan al menos {len(SPLIT_NAMES)} guide_id distintos para crear train/val/test"
        )

    total_records = len(df)
    total_positive = int(df["label"].sum())
    largest_share = max(guide.n_records for guide in stats) / total_records
    tolerance = max(cfg.split_tolerance, 1.5 * largest_share)

    rng = random.Random(cfg.seed)
    remaining = list(stats)
    rng.shuffle(remaining)

    selected: dict[str, list[GuideStats]] = {}
    for name, ratio in (("val", cfg.val_ratio), ("test", cfg.test_ratio)):
        picked = _greedy_pick(
            remaining,
            target_records=ratio * total_records,
            target_positive=ratio * total_positive,
        )
        selected[name] = picked
        picked_ids = {guide.guide_id for guide in picked}
        remaining = [guide for guide in remaining if guide.guide_id not in picked_ids]

    selected["train"] = remaining
    splits = {
        name: df[df["guide_id"].isin({guide.guide_id for guide in guides})].reset_index(drop=True)
        for name, guides in selected.items()
    }

    _restore_class_coverage(splits)
    return splits, tolerance, largest_share


def _greedy_pick(
    candidates: list[GuideStats],
    *,
    target_records: float,
    target_positive: float,
) -> list[GuideStats]:
    """Pick a prefix of shuffled guides that best approximates both targets."""

    picked: list[GuideStats] = []
    pool = list(candidates)
    n_records = 0.0
    n_positive = 0.0

    while pool:
        best_index = min(
            range(len(pool)),
            key=lambda index: _split_distance(
                n_records + pool[index].n_records,
                n_positive + pool[index].n_positive,
                target_records,
                target_positive,
            ),
        )
        best = pool[best_index]
        current_distance = _split_distance(
            n_records,
            n_positive,
            target_records,
            target_positive,
        )
        next_distance = _split_distance(
            n_records + best.n_records,
            n_positive + best.n_positive,
            target_records,
            target_positive,
        )

        if picked and next_distance >= current_distance:
            break

        picked.append(best)
        n_records += best.n_records
        n_positive += best.n_positive
        pool.pop(best_index)

    return picked


def _split_distance(
    n_records: float,
    n_positive: float,
    target_records: float,
    target_positive: float,
) -> float:
    record_term = abs(n_records - target_records) / max(target_records, 1.0)
    positive_term = abs(n_positive - target_positive) / max(target_positive, 1.0)
    return record_term + positive_term


def _restore_class_coverage(splits: dict[str, pd.DataFrame]) -> None:
    """Move guides from train when val/test lack one of the two classes."""

    for name in ("val", "test"):
        split = splits[name]
        if split.empty:
            continue
        missing = {0, 1} - set(split["label"].unique().tolist())
        if not missing:
            continue

        needed = missing.pop()
        train = splits["train"]
        donor_ids = [
            guide_id
            for guide_id, group in train.groupby("guide_id", sort=True)
            if needed in set(group["label"].unique().tolist())
        ]
        if not donor_ids:
            raise ValueError(
                f"El split {name} no contiene ambas clases y train no puede ceder una guía "
                f"con label={needed}"
            )

        donor = donor_ids[0]
        donated = train[train["guide_id"] == donor]
        splits["train"] = train[train["guide_id"] != donor].reset_index(drop=True)
        splits[name] = pd.concat([split, donated], ignore_index=True)


def _check_split_contract(
    df: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    cfg: DataConfig,
    *,
    tolerance: float,
    largest_share: float,
) -> None:
    total_records = len(df)
    total_positive = int(df["label"].sum())
    guides: dict[str, set[str]] = {}

    for name in SPLIT_NAMES:
        split = splits[name]
        if split.empty:
            raise ValueError(f"El split {name} quedó vacío; revisa ratios y guide_id")
        if split["label"].nunique() < 2:
            raise ValueError(f"El split {name} no contiene ambas clases; no se puede estratificar")

        ratio = getattr(cfg, f"{name}_ratio")
        record_share = len(split) / total_records
        positive_share = int(split["label"].sum()) / max(total_positive, 1)
        if abs(record_share - ratio) > tolerance:
            raise ValueError(
                f"El split {name} tiene {record_share:.3f} de los registros y se esperaba "
                f"{ratio:.3f} ± {tolerance:.3f}"
            )
        if abs(positive_share - ratio) > tolerance:
            raise ValueError(
                f"El split {name} tiene {positive_share:.3f} de los positivos y se esperaba "
                f"{ratio:.3f} ± {tolerance:.3f}"
            )

        guides[name] = set(split["guide_id"])

    all_pairs_disjoint = (
        not (guides["train"] & guides["val"])
        and not (guides["train"] & guides["test"])
        and not (guides["val"] & guides["test"])
    )
    if not all_pairs_disjoint:
        raise RuntimeError("Fuga de guide_id entre splits")
    if guides["train"] | guides["val"] | guides["test"] != set(df["guide_id"]):
        raise RuntimeError("Los splits no cubren todos los guide_id")

    assert largest_share > 0.0


def _write_split_artifacts(
    df: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    cfg: DataConfig,
    *,
    tolerance: float,
    largest_share: float,
) -> None:
    splits_dir = Path(cfg.splits_dir)
    manifest: dict[str, Any] = {
        "schema_version": _SPLIT_SCHEMA_VERSION,
        "seed": cfg.seed,
        "ratios": {
            "train": cfg.train_ratio,
            "val": cfg.val_ratio,
            "test": cfg.test_ratio,
        },
        "tolerance": tolerance,
        "largest_guide_share": largest_share,
        "dataset": {
            "n_records": len(df),
            "n_guides": int(df["guide_id"].nunique()),
            "sha256": _frame_sha256(df),
        },
        "splits": {},
    }

    for name in SPLIT_NAMES:
        split = splits[name]
        path = write_once_parquet(splits_dir / f"{name}.parquet", split)
        manifest["splits"][name] = {
            "n_records": len(split),
            "n_guides": int(split["guide_id"].nunique()),
            "positive_rate": float(split["label"].mean()),
            "sha256": sha256_file(path),
        }

    write_once_json(splits_dir / "manifest.json", manifest)


def load_splits(cfg: DataConfig) -> dict[str, pd.DataFrame]:
    """Read split Parquet files and verify them against the manifest hashes."""

    splits_dir = Path(cfg.splits_dir)
    manifest_path = splits_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No existe {manifest_path}; ejecuta prepare_splits o scripts/01_prepare_data.py"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("seed") != cfg.seed:
        raise ValueError(
            f"Los splits se generaron con seed={manifest.get('seed')} y la config usa "
            f"seed={cfg.seed}"
        )

    expected = manifest.get("splits", {})
    splits: dict[str, pd.DataFrame] = {}
    for name in SPLIT_NAMES:
        path = splits_dir / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Falta el split {name}: {path}")
        if name not in expected:
            raise ValueError(f"El manifiesto no describe el split {name}")
        actual_hash = sha256_file(path)
        if actual_hash != expected[name]["sha256"]:
            raise ValueError(
                f"El hash de {path} no coincide con manifest.json; los splits fueron alterados"
            )
        splits[name] = pd.read_parquet(path)

    return splits


def build_dataloaders(
    splits: dict[str, pd.DataFrame],
    tokenizer: PreTrainedTokenizerBase,
    cfg: DataConfig,
) -> dict[str, DataLoader]:
    """Tokenize existing splits into deterministic DataLoaders (pure)."""

    missing = sorted(set(SPLIT_NAMES) - set(splits))
    extra = sorted(set(splits) - set(SPLIT_NAMES))
    if missing or extra:
        raise ValueError(
            f"Splits inválidos. Faltan: {missing or 'ninguno'}. Sobran: {extra or 'ninguno'}"
        )

    loaders: dict[str, DataLoader] = {}
    for offset, split_name in enumerate(SPLIT_NAMES):
        split_df = validate_circle_seq(splits[split_name])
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


def generate_synthetic_circle_seq(cfg: DataConfig) -> pd.DataFrame:
    """Build a deterministic mock dataset with mismatches, bulges and both labels."""

    rng = random.Random(cfg.seed)
    rows: list[dict[str, Any]] = []
    used_guides: set[str] = set()

    for guide_index in range(cfg.synthetic_guides):
        while True:
            guide = "".join(rng.choice("ACGT") for _ in range(_GUIDE_NON_GAP_LENGTH))
            if guide not in used_guides:
                used_guides.add(guide)
                break

        for record_index in range(cfg.synthetic_records_per_guide):
            position = record_index % _GUIDE_NON_GAP_LENGTH
            target = list(guide)
            target[position] = rng.choice([base for base in "ACGT" if base != target[position]])
            bulge_type = "none"

            if record_index % 5 == 2:
                # DNA bulge: the aligned target is missing one base (gap in target).
                target[position] = "-"
                bulge_type = "DNA"
            elif record_index % 7 == 3:
                # RNA bulge: the aligned guide is missing one base (gap in guide).
                guide_with_gap = guide[:position] + "-" + guide[position:]
                target = list(guide_with_gap)
                target[position] = rng.choice("ACGT")
                rows.append(
                    _synthetic_row(
                        guide_index=guide_index,
                        record_index=record_index,
                        guide_seq=guide_with_gap,
                        target_seq="".join(target),
                        label=record_index % 2,
                        bulge_type="RNA",
                    )
                )
                continue

            rows.append(
                _synthetic_row(
                    guide_index=guide_index,
                    record_index=record_index,
                    guide_seq=guide,
                    target_seq="".join(target),
                    label=record_index % 2,
                    bulge_type=bulge_type,
                )
            )

    return validate_circle_seq(pd.DataFrame(rows, columns=list(REQUIRED_COLUMNS)))


def _synthetic_row(
    *,
    guide_index: int,
    record_index: int,
    guide_seq: str,
    target_seq: str,
    label: int,
    bulge_type: str,
) -> dict[str, Any]:
    mismatches = int(
        sum(
            1
            for guide_base, target_base in zip(guide_seq, target_seq, strict=True)
            if guide_base != "-" and target_base != "-" and guide_base != target_base
        )
    )
    return {
        "record_id": f"R{guide_index:03d}_{record_index:02d}",
        "guide_id": f"G{guide_index:03d}",
        "guide_seq": guide_seq,
        "target_seq": target_seq,
        "label": label,
        "chrom": f"chr{guide_index % 22 + 1}",
        "pos": 1000 + guide_index * 100 + record_index,
        "strand": "+" if guide_index % 2 == 0 else "-",
        "mismatches": mismatches,
        "bulge_type": bulge_type,
        "source_assay": _SOURCE_ASSAY,
    }


def _frame_sha256(df: pd.DataFrame) -> str:
    values = pd.util.hash_pandas_object(df, index=False).to_numpy(dtype="uint64")
    return sha256_bytes(values.tobytes())


class _CircleSeqDataset(Dataset):
    def __init__(self, encodings: Any, labels: np.ndarray, guide_ids: list[str]) -> None:
        self.encodings = {key: torch.as_tensor(value) for key, value in dict(encodings).items()}
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.guide_ids = list(guide_ids)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.labels[index]
        item["guide_id"] = self.guide_ids[index]
        return item


def _seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
