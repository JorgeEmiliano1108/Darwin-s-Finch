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
from collections.abc import Callable, Iterable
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
from darwin_ann.reproducibility import seed_worker, seeded_generator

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
_SPLIT_SCHEMA_VERSION = 2
_GROUP_COLUMN = "_split_group"


@dataclass(frozen=True)
class GroupStats:
    """Record and positive counts for one indivisible split group."""

    group_id: str
    n_records: int
    n_positive: int


@dataclass(frozen=True)
class SplitPlan:
    """A holdout split fully checked but not yet written."""

    splits: dict[str, pd.DataFrame]
    labeled: pd.DataFrame
    tolerance: float
    largest_group_share: float
    grouping: dict[str, Any]
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class FoldPlan:
    """K grouped folds fully checked but not yet written."""

    folds: dict[int, dict[str, pd.DataFrame]]
    k: int
    grouping: dict[str, Any]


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

    observed = observed_mismatches(out["guide_seq"], out["target_seq"])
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

    out["source_assay"] = out["source_assay"].astype(str).str.strip()
    if out["source_assay"].str.len().eq(0).any():
        raise ValueError("source_assay no puede estar vacío: declara el ensayo de origen")

    if out.duplicated(subset=["guide_seq", "target_seq"]).any():
        raise ValueError("Existen pares (guide_seq, target_seq) duplicados")

    return out.loc[:, list(REQUIRED_COLUMNS)].reset_index(drop=True)


def observed_mismatches(guide: pd.Series, target: pd.Series) -> np.ndarray:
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


def plan_splits(
    df: pd.DataFrame,
    cfg: DataConfig,
    *,
    negatives: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> SplitPlan:
    """Assign whole groups to train/val/test and validate the result (pure).

    When ``negatives`` is given it is applied to each split *after* the group
    assignment, so a derived negative can only use donors from its own split.
    Deriving negatives before splitting would leak near-duplicate targets
    across partitions.
    """

    validated = validate_circle_seq(df)
    splits, tolerance, largest_share, grouping, diagnostics = _assign_splits(
        validated, cfg, restore_coverage=negatives is None
    )
    labeled = validated
    if negatives is not None:
        splits = {name: validate_circle_seq(negatives(split)) for name, split in splits.items()}
        labeled = pd.concat(splits.values(), ignore_index=True)
    _check_split_contract(labeled, splits, cfg, tolerance=tolerance, grouping=grouping)
    return SplitPlan(
        splits=splits,
        labeled=labeled,
        tolerance=tolerance,
        largest_group_share=largest_share,
        grouping=grouping,
        diagnostics=diagnostics,
    )


def prepare_splits(
    df: pd.DataFrame,
    cfg: DataConfig,
    *,
    negatives: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Plan a holdout split, then write its artifacts once."""

    plan = plan_splits(df, cfg, negatives=negatives)
    _write_split_artifacts(plan, cfg)
    return plan.splits


def plan_folds(
    df: pd.DataFrame,
    cfg: DataConfig,
    *,
    k: int | None = None,
    negatives: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> FoldPlan:
    """Build K grouped folds over the development split and validate them (pure).

    The outer test split is fixed for every fold. ``train``/``val`` come from
    partitioning the outer train+val groups into K folds: fold i is validation
    once and training the other K-1 times. Per-fold ratios are therefore
    approximately ``(K-2)/K`` and ``1/K`` plus the fixed outer test, not the
    outer 80/10/10. When ``negatives`` is given it is applied per fold after the
    partition, so a fold negative never uses a donor from another partition.
    """

    validated = validate_circle_seq(df)
    folds = cfg.folds if k is None else k
    if isinstance(folds, bool) or not isinstance(folds, int) or folds < 2:
        raise ValueError("k debe ser un entero mayor o igual que 2")
    if folds > 10:
        raise ValueError("k no puede superar 10")
    if cfg.folds != 1 and folds != cfg.folds:
        raise ValueError(f"k={folds} no coincide con la configuración (folds={cfg.folds})")

    outer, _, _, grouping, _ = _assign_splits(validated, cfg, restore_coverage=negatives is None)
    mapping = _build_split_groups(validated, cfg)
    development_ids = set(outer["train"]["guide_id"]) | set(outer["val"]["guide_id"])
    development = validated[validated["guide_id"].isin(development_ids)].copy()
    development[_GROUP_COLUMN] = development["guide_id"].map(mapping)
    test = outer["test"].copy()
    test[_GROUP_COLUMN] = test["guide_id"].map(mapping)
    if development.empty or test.empty:
        raise ValueError("Los splits exteriores quedaron vacíos; no se pueden crear folds")

    def derive(part: pd.DataFrame) -> pd.DataFrame:
        labeled = validate_circle_seq(negatives(part.drop(columns=[_GROUP_COLUMN])))
        labeled[_GROUP_COLUMN] = labeled["guide_id"].map(mapping)
        return labeled

    test_labeled = derive(test) if negatives is not None else test
    partitions = _partition_groups(_group_stats(development, _GROUP_COLUMN), folds, cfg.seed)
    results: dict[int, dict[str, pd.DataFrame]] = {}
    for index, groups in enumerate(partitions):
        validation_ids = {item.group_id for item in groups}
        fold = {
            "train": development[~development[_GROUP_COLUMN].isin(validation_ids)].reset_index(
                drop=True
            ),
            "val": development[development[_GROUP_COLUMN].isin(validation_ids)].reset_index(
                drop=True
            ),
            "test": test_labeled.copy(),
        }
        if negatives is not None:
            fold["train"] = derive(fold["train"])
            fold["val"] = derive(fold["val"])
        else:
            _restore_class_coverage(fold, _GROUP_COLUMN)
        _check_fold_contract(fold, cfg, grouping)
        results[index] = {
            name: split.drop(columns=[_GROUP_COLUMN], errors="ignore").reset_index(drop=True)
            for name, split in fold.items()
        }

    return FoldPlan(folds=results, k=folds, grouping=grouping)


def prepare_folds(
    df: pd.DataFrame,
    cfg: DataConfig,
    *,
    k: int | None = None,
    negatives: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> dict[int, dict[str, pd.DataFrame]]:
    """Plan K grouped folds, then write their artifacts once."""

    plan = plan_folds(df, cfg, k=k, negatives=negatives)
    _write_fold_artifacts(cfg, plan)
    return plan.folds


def _partition_groups(
    stats: list[GroupStats],
    k: int,
    seed: int,
) -> list[list[GroupStats]]:
    """Balance groups across K folds by record count and positive count."""

    if len(stats) < k:
        raise ValueError(f"Se necesitan al menos {k} grupos para crear {k} folds")

    rng = random.Random(seed)
    pool = list(stats)
    rng.shuffle(pool)
    totals = [[0, 0] for _ in range(k)]
    partitions: list[list[GroupStats]] = [[] for _ in range(k)]
    for item in sorted(pool, key=lambda stat: (-stat.n_records, stat.group_id)):
        index = min(
            range(k), key=lambda position: (totals[position][0], totals[position][1], position)
        )
        partitions[index].append(item)
        totals[index][0] += item.n_records
        totals[index][1] += item.n_positive
    return partitions


def _check_fold_contract(
    splits: dict[str, pd.DataFrame],
    cfg: DataConfig,
    grouping: dict[str, Any],
) -> None:
    _check_common_contract(splits, cfg, grouping, context="fold")
    counts = split_group_counts(pd.concat(splits.values(), ignore_index=True), splits, cfg)
    _check_min_holdout_groups(counts, cfg, context="fold")


def _write_fold_artifacts(cfg: DataConfig, plan: FoldPlan) -> None:
    folds_dir = Path(cfg.splits_dir) / "folds"
    summary: dict[str, Any] = {
        "schema_version": _SPLIT_SCHEMA_VERSION,
        "protocol": "kfold",
        "k": plan.k,
        "seed": cfg.seed,
        "grouping": plan.grouping,
        "folds": {},
    }

    for index, splits in sorted(plan.folds.items()):
        fold_dir = folds_dir / f"fold_{index}"
        counts = split_group_counts(pd.concat(splits.values(), ignore_index=True), splits, cfg)
        total = sum(len(part) for part in splits.values())
        manifest: dict[str, Any] = {
            "schema_version": _SPLIT_SCHEMA_VERSION,
            "protocol": "kfold",
            "fold": index,
            "k": plan.k,
            "seed": cfg.seed,
            "ratios": {name: len(splits[name]) / total for name in SPLIT_NAMES},
            "min_holdout_groups": cfg.min_holdout_groups,
            "grouping": plan.grouping,
            "negatives": _negatives_summary(splits),
            "splits": {},
        }
        for name in SPLIT_NAMES:
            split = splits[name]
            path = write_once_parquet(fold_dir / f"{name}.parquet", split)
            manifest["splits"][name] = {
                "n_records": len(split),
                "n_guides": int(split["guide_id"].nunique()),
                "n_unique_guide_seqs": len(guide_sequences(split)),
                "n_groups": counts[name],
                "positive_rate": float(split["label"].mean()),
                "sha256": sha256_file(path),
            }
        write_once_json(fold_dir / "manifest.json", manifest)
        summary["folds"][str(index)] = {
            name: manifest["splits"][name]["sha256"] for name in SPLIT_NAMES
        }

    write_once_json(folds_dir / "manifest.json", summary)


def _negatives_summary(splits: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Realized positive/negative counts, so a ratio drift is visible."""

    per_split = {
        name: {
            "n_positives": int((split["label"] == 1).sum()),
            "n_negatives": int((split["label"] == 0).sum()),
        }
        for name, split in splits.items()
    }
    n_positives = sum(entry["n_positives"] for entry in per_split.values())
    n_negatives = sum(entry["n_negatives"] for entry in per_split.values())
    return {
        "enabled": n_negatives > 0,
        "n_positives": n_positives,
        "n_negatives": n_negatives,
        "realized_ratio": n_negatives / max(n_positives, 1),
        "per_split": per_split,
    }


def _group_stats(df: pd.DataFrame, group_column: str) -> list[GroupStats]:
    grouped = df.groupby(group_column, sort=True)["label"].agg(["size", "sum"])
    return [
        GroupStats(group_id=str(group), n_records=int(row["size"]), n_positive=int(row["sum"]))
        for group, row in grouped.iterrows()
    ]


def _assign_splits(
    df: pd.DataFrame,
    cfg: DataConfig,
    *,
    restore_coverage: bool = True,
) -> tuple[dict[str, pd.DataFrame], float, float, dict[str, Any], dict[str, Any]]:
    grouped = cfg.homology_identity is not None or bool(cfg.holdout_chromosomes)
    holdout_groups: set[str] = set()

    # Identical guide sequences are always one indivisible group, even without
    # homology grouping: guide_id is provenance (cell-line replicates), not an
    # independent unit.
    mapping = _build_split_groups(df, cfg)
    work = df.copy()
    work[_GROUP_COLUMN] = work["guide_id"].map(mapping)
    group_column = _GROUP_COLUMN
    if cfg.holdout_chromosomes:
        holdout = set(cfg.holdout_chromosomes)
        group_chroms = work.groupby(group_column, sort=True)["chrom"].agg(set)
        holdout_groups = {str(group) for group, chroms in group_chroms.items() if chroms & holdout}

    stats = _group_stats(work, group_column)
    if len(stats) < len(SPLIT_NAMES):
        raise ValueError(
            f"Se necesitan al menos {len(SPLIT_NAMES)} grupos distintos para crear train/val/test"
        )

    total_records = len(work)
    total_positive = int(work["label"].sum())
    largest_share = max(item.n_records for item in stats) / total_records
    # Groups are indivisible, so the record share can overshoot by at most one
    # group: that is the tightest tolerance that is always feasible. A group
    # holding half the records or more makes any holdout a lottery on it, so
    # that case is rejected unless the caller opts in explicitly. Both facts
    # are recorded in the manifest instead of widening the tolerance silently.
    if largest_share >= 0.5 and not cfg.relaxed_split_tolerance:
        raise ValueError(
            f"Un grupo concentra {largest_share:.3f} de los registros: los ratios "
            f"{cfg.train_ratio:.2f}/{cfg.val_ratio:.2f}/{cfg.test_ratio:.2f} no son defendibles. "
            "Reduce el tamaño del grupo, cambia de protocolo (K-fold) o activa "
            "relaxed_split_tolerance de forma justificada."
        )
    tolerance = max(cfg.split_tolerance, largest_share)
    tolerance_mode = "granularity" if tolerance > cfg.split_tolerance else "strict"
    if cfg.relaxed_split_tolerance:
        tolerance_mode = "relaxed"

    rng = random.Random(cfg.seed)
    remaining = list(stats)
    rng.shuffle(remaining)

    selected: dict[str, list[GroupStats]] = {}
    for name, ratio in (("val", cfg.val_ratio), ("test", cfg.test_ratio)):
        forced: list[GroupStats] = []
        if name == "test" and holdout_groups:
            forced = [item for item in remaining if item.group_id in holdout_groups]
        pool = [item for item in remaining if item not in forced]
        picked = forced + _greedy_pick(
            pool,
            target_records=max(0.0, ratio * total_records - sum(i.n_records for i in forced)),
            target_positive=max(0.0, ratio * total_positive - sum(i.n_positive for i in forced)),
        )
        selected[name] = picked
        picked_ids = {item.group_id for item in picked}
        remaining = [item for item in remaining if item.group_id not in picked_ids]

    selected["train"] = remaining
    splits = {
        name: work[work[group_column].isin({item.group_id for item in groups})].reset_index(
            drop=True
        )
        for name, groups in selected.items()
    }

    moves = _restore_class_coverage(splits, group_column) if restore_coverage else []
    split_n_groups = {name: int(splits[name][group_column].nunique()) for name in SPLIT_NAMES}
    splits = {name: split.drop(columns=[_GROUP_COLUMN]) for name, split in splits.items()}

    grouping: dict[str, Any] = {
        "mode": "homology_chromosome" if grouped else "guide",
        "unit": "guide_seq",
        "homology_identity": cfg.homology_identity,
        "holdout_chromosomes": list(cfg.holdout_chromosomes),
        "n_groups": len(stats),
        "split_n_groups": split_n_groups,
    }
    diagnostics: dict[str, Any] = {
        "tolerance_mode": tolerance_mode,
        "class_coverage_moves": moves,
    }
    return splits, tolerance, largest_share, grouping, diagnostics


def _build_split_groups(df: pd.DataFrame, cfg: DataConfig) -> dict[str, str]:
    """Union guides that share a chromosome or exceed the homology threshold.

    The pairwise homology scan is O(G^2) over guides, which is adequate for the
    thesis-scale extracts; a pigeonhole prefilter is the next step if G grows.
    """

    guides = sorted(str(guide) for guide in df["guide_id"].unique())
    parent = {guide: guide for guide in guides}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(first: str, second: str) -> None:
        root_first, root_second = find(first), find(second)
        if root_first != root_second:
            low, high = sorted((root_first, root_second))
            parent[high] = low

    # The same guide sequence under several guide_id values is one unit: the
    # ids are provenance (cell-line replicates), not independent samples.
    pairs = df[["guide_id", "guide_seq"]].drop_duplicates()
    keys = pairs["guide_seq"].astype(str).str.replace("-", "", regex=False).str.upper()
    for _, members in pairs.assign(_key=keys).groupby("_key", sort=True)["guide_id"]:
        ordered = sorted({str(member) for member in members})
        for other in ordered[1:]:
            union(ordered[0], other)

    if cfg.holdout_chromosomes:
        # Only union by chromosome when a holdout is requested: real
        # CIRCLE-Seq guides have off-target sites on many chromosomes, so an
        # unconditional union would collapse every guide into one group.
        for _, members in df.groupby("chrom", sort=True)["guide_id"]:
            ordered = sorted(set(str(member) for member in members))
            for other in ordered[1:]:
                union(ordered[0], other)

    if cfg.homology_identity is not None:
        sequences = (
            df.groupby("guide_id", sort=True)["guide_seq"]
            .first()
            .map(lambda value: str(value).replace("-", "").upper())
        )
        items = [(str(guide), str(sequence)) for guide, sequence in sequences.items()]
        for index, (guide, sequence) in enumerate(items):
            for other_guide, other_sequence in items[index + 1 :]:
                if _hamming_identity(sequence, other_sequence) >= cfg.homology_identity:
                    union(guide, other_guide)

    return {guide: find(guide) for guide in guides}


def _near_duplicate_pairs(
    left_targets: Iterable[str],
    right_targets: Iterable[str],
    identity: float,
    *,
    k: int = 8,
) -> set[tuple[str, str]]:
    """Return target pairs, one from each side, sharing at least ``identity``.

    Candidates are prefiltered by shared k-mers so the scan stays linear in the
    number of targets instead of comparing every pair.
    """

    right_sequences = sorted({str(seq) for seq in right_targets})
    index: dict[str, set[str]] = {}
    for sequence in right_sequences:
        for kmer in _kmers(sequence, k):
            index.setdefault(kmer, set()).add(sequence)

    matches: set[tuple[str, str]] = set()
    for sequence in sorted({str(seq) for seq in left_targets}):
        candidates: set[str] = set()
        for kmer in _kmers(sequence, k):
            candidates |= index.get(kmer, set())
        for other in candidates:
            if _hamming_identity(sequence, other) >= identity:
                matches.add((sequence, other))
    return matches


def _near_duplicate_targets(
    left: pd.DataFrame,
    right: pd.DataFrame,
    identity: float,
    *,
    k: int = 8,
) -> int:
    """Count cross-split target pairs sharing at least ``identity``."""

    return len(_near_duplicate_pairs(left["target_seq"], right["target_seq"], identity, k=k))


def cross_guide_target_conflicts(
    frame: pd.DataFrame,
    *,
    identity: float = 0.9,
    k: int = 8,
) -> tuple[tuple[str, str, str, str], ...]:
    """Return near-duplicate target pairs owned by different guides.

    Each item is ``(guide_a, guide_b, target_a, target_b)``. A guide-disjoint
    split can still put ``target_a`` in train and ``target_b`` in test, so these
    pairs are the residual leak that the target-identity gate rejects.
    """

    if not 0.0 < identity <= 1.0:
        raise ValueError("identity debe estar en (0, 1]")
    for column in ("guide_seq", "target_seq"):
        if column not in frame.columns:
            raise ValueError(f"Falta la columna {column}")

    by_guide = {str(guide): part for guide, part in frame.groupby("guide_seq", sort=True)}
    guides = sorted(by_guide)
    conflicts: set[tuple[str, str, str, str]] = set()
    for index, first in enumerate(guides):
        for second in guides[index + 1 :]:
            for left, right in _near_duplicate_pairs(
                by_guide[first]["target_seq"],
                by_guide[second]["target_seq"],
                identity,
                k=k,
            ):
                conflicts.add((first, second, left, right))
    return tuple(sorted(conflicts))


def quarantine_cross_guide_targets(
    frame: pd.DataFrame,
    *,
    identity: float = 0.9,
    k: int = 8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop every target involved in a cross-guide near-duplicate pair.

    Removing both sides of each pair cannot create a new pair, so the returned
    frame has no cross-guide conflict at ``identity``. The manifest records
    exactly what was removed; the raw source is never modified.
    """

    conflicts = cross_guide_target_conflicts(frame, identity=identity, k=k)
    quarantined = sorted({target for _, _, left, right in conflicts for target in (left, right)})
    kept = frame[~frame["target_seq"].astype(str).isin(set(quarantined))].reset_index(drop=True)
    if kept.empty:
        raise ValueError("La cuarentena de targets vaciaría el dataset")
    manifest: dict[str, Any] = {
        "method": "cross_guide_target_quarantine",
        "identity": identity,
        "k": k,
        "n_pairs": len(conflicts),
        "n_targets": len(quarantined),
        "n_records_removed": len(frame) - len(kept),
        "targets": quarantined,
    }
    return kept, manifest


def _kmers(sequence: str, k: int) -> set[str]:
    if len(sequence) < k:
        return {sequence}
    return {sequence[index : index + k] for index in range(len(sequence) - k + 1)}


def guide_sequences(frame: pd.DataFrame) -> set[str]:
    """Guide identity without alignment gaps, so RNA bulges compare equal."""

    return set(frame["guide_seq"].astype(str).str.replace("-", "", regex=False).str.upper())


def _hamming_identity(first: str, second: str) -> float:
    """Identity over ungapped bases, normalized by the longer sequence."""

    left = first.replace("-", "")
    right = second.replace("-", "")
    if not left or not right:
        return 0.0
    shared = min(len(left), len(right))
    matches = sum(1 for a, b in zip(left[:shared], right[:shared], strict=True) if a == b)
    return matches / max(len(left), len(right))


def _greedy_pick(
    candidates: list[GroupStats],
    *,
    target_records: float,
    target_positive: float,
) -> list[GroupStats]:
    """Pick a prefix of shuffled groups that best approximates both targets."""

    if target_records <= 0.0 and target_positive <= 0.0:
        return []
    picked: list[GroupStats] = []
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


def _restore_class_coverage(
    splits: dict[str, pd.DataFrame],
    group_column: str = "guide_id",
) -> list[dict[str, Any]]:
    """Move the smallest suitable group from train when val/test lack a class.

    Every move is returned so the manifest can record it: silently reshuffling
    groups after the greedy assignment would hide a ratio change.
    """

    moves: list[dict[str, Any]] = []
    for name in ("val", "test"):
        split = splits[name]
        if split.empty:
            continue
        missing = {0, 1} - set(split["label"].unique().tolist())
        if not missing:
            continue

        needed = missing.pop()
        train = splits["train"]
        donors = [
            (len(group), str(group_id))
            for group_id, group in train.groupby(group_column, sort=True)
            if needed in set(group["label"].unique().tolist())
        ]
        if not donors:
            raise ValueError(
                f"El split {name} no contiene ambas clases y train no puede ceder un grupo "
                f"con label={needed}"
            )

        _, donor = min(donors)
        donated = train[train[group_column] == donor]
        remaining = train[train[group_column] != donor]
        if remaining.empty:
            raise ValueError(
                f"Mover el grupo {donor} para cubrir label={needed} en {name} vaciaría train"
            )
        moves.append(
            {
                "split": name,
                "label": int(needed),
                "group": donor,
                "n_records": len(donated),
            }
        )
        splits["train"] = remaining.reset_index(drop=True)
        splits[name] = pd.concat([split, donated], ignore_index=True)
    return moves


def _check_split_contract(
    df: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    cfg: DataConfig,
    *,
    tolerance: float,
    grouping: dict[str, Any],
) -> None:
    _check_common_contract(splits, cfg, grouping, context="split")

    if sum(len(splits[name]) for name in SPLIT_NAMES) != len(df):
        raise RuntimeError("Las particiones no cubren todos los registros")

    total_records = len(df)
    total_positive = int(df["label"].sum())
    for name in SPLIT_NAMES:
        split = splits[name]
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

    counts = split_group_counts(df, splits, cfg)
    recorded = grouping.get("split_n_groups")
    if recorded is not None:
        recorded_counts = {name: int(recorded[name]) for name in SPLIT_NAMES}
        if recorded_counts != counts:
            raise RuntimeError(
                f"Los grupos por split del manifiesto {recorded_counts} no coinciden con los "
                f"datos {counts}"
            )
    _check_min_holdout_groups(counts, cfg, context="split")


def _check_common_contract(
    splits: dict[str, pd.DataFrame],
    cfg: DataConfig,
    grouping: dict[str, Any],
    *,
    context: str,
) -> None:
    for name in SPLIT_NAMES:
        split = splits[name]
        if split.empty:
            raise ValueError(f"El {context} {name} quedó vacío; revisa ratios y grupos")
        if split["label"].nunique() < 2:
            raise ValueError(
                f"El {context} {name} no contiene ambas clases; no se puede estratificar"
            )

    ids = pd.concat([splits[name]["record_id"] for name in SPLIT_NAMES], ignore_index=True)
    duplicated = ids[ids.duplicated()]
    if not duplicated.empty:
        raise RuntimeError(
            f"record_id duplicado entre particiones del {context}: "
            f"{sorted(set(duplicated.astype(str)))[:5]}"
        )

    leaks = detect_split_leaks(
        splits,
        include_chromosomes=bool(grouping["holdout_chromosomes"]),
        homology_identity=cfg.homology_identity,
        target_identity=cfg.target_identity,
    )
    if leaks:
        raise RuntimeError("Fugas entre particiones: " + "; ".join(leaks))

    if grouping["holdout_chromosomes"]:
        holdout = set(grouping["holdout_chromosomes"])
        if holdout and not holdout <= set(splits["test"]["chrom"]):
            missing = sorted(holdout - set(splits["test"]["chrom"]))
            raise RuntimeError(f"Los cromosomas de holdout deben quedar en test: {missing}")


def split_group_counts(
    df: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    cfg: DataConfig,
) -> dict[str, int]:
    """Count indivisible groups per split by recomputing the grouping.

    Recomputed from the data instead of trusting the manifest, so a stale or
    edited manifest cannot claim more groups than the extract supports.
    """

    mapping = _build_split_groups(df, cfg)
    counts: dict[str, int] = {}
    for name in SPLIT_NAMES:
        guides = set(splits[name]["guide_id"])
        unknown = guides - set(mapping)
        if unknown:
            raise RuntimeError(f"Guías sin grupo en {name}: {sorted(unknown)[:5]}")
        counts[name] = len({mapping[guide] for guide in guides})
    return counts


def _check_min_holdout_groups(
    counts: dict[str, int],
    cfg: DataConfig,
    *,
    context: str,
) -> None:
    for name in ("val", "test"):
        if counts[name] < cfg.min_holdout_groups:
            raise ValueError(
                f"El {context} {name} tiene {counts[name]} grupo(s) y "
                f"min_holdout_groups={cfg.min_holdout_groups}; amplía la fuente de datos "
                "o cambia de protocolo"
            )


def detect_split_leaks(
    splits: dict[str, pd.DataFrame],
    *,
    include_chromosomes: bool = False,
    homology_identity: float | None = None,
    target_identity: float | None = None,
) -> tuple[str, ...]:
    """Return cross-split leaks: shared guides, duplicate pairs, chromosomes, homologs.

    The homology scan compares guide sequences across splits and is O(G^2), so
    it is meant for contract tests and small extracts, not the training loop.
    ``target_identity`` flags near-duplicate target sequences across splits
    (for example a derived negative built from a donor in another split).
    """

    missing = [name for name in SPLIT_NAMES if name not in splits]
    if missing:
        raise ValueError(f"Faltan splits: {missing}")
    if homology_identity is not None and not 0.0 <= homology_identity <= 1.0:
        raise ValueError("homology_identity debe estar en [0, 1]")
    if target_identity is not None and not 0.0 < target_identity <= 1.0:
        raise ValueError("target_identity debe estar en (0, 1]")

    leaks: list[str] = []
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        left, right = splits[first], splits[second]
        shared_guides = set(left["guide_id"]) & set(right["guide_id"])
        if shared_guides:
            leaks.append(
                f"guide_id compartido entre {first} y {second}: {sorted(shared_guides)[:5]}"
            )

        left_pairs = set(map(tuple, left[["guide_seq", "target_seq"]].to_numpy()))
        right_pairs = set(map(tuple, right[["guide_seq", "target_seq"]].to_numpy()))
        duplicated = left_pairs & right_pairs
        if duplicated:
            leaks.append(
                f"par (guide_seq, target_seq) duplicado entre {first} y {second}: {len(duplicated)}"
            )

        shared_sequences = guide_sequences(left) & guide_sequences(right)
        if shared_sequences:
            leaks.append(f"guide_seq compartido entre {first} y {second}: {len(shared_sequences)}")

        if include_chromosomes:
            shared_chrom = set(left["chrom"]) & set(right["chrom"])
            if shared_chrom:
                leaks.append(
                    f"cromosoma compartido entre {first} y {second}: {sorted(shared_chrom)}"
                )

        if target_identity is not None:
            near = _near_duplicate_targets(left, right, target_identity)
            if near:
                leaks.append(
                    f"target casi duplicado entre {first} y {second}: {near} pares "
                    f"(identidad >= {target_identity})"
                )

        if homology_identity is not None:
            left_guides = left.groupby("guide_id", sort=True)["guide_seq"].first()
            right_guides = right.groupby("guide_id", sort=True)["guide_seq"].first()
            for first_id, first_seq in left_guides.items():
                for second_id, second_seq in right_guides.items():
                    if _hamming_identity(str(first_seq), str(second_seq)) >= homology_identity:
                        leaks.append(
                            f"homología entre {first_id} ({first}) y {second_id} ({second})"
                        )
    return tuple(leaks)


def _write_split_artifacts(plan: SplitPlan, cfg: DataConfig) -> None:
    splits_dir = Path(cfg.splits_dir)
    manifest: dict[str, Any] = {
        "schema_version": _SPLIT_SCHEMA_VERSION,
        "protocol": "holdout",
        "seed": cfg.seed,
        "ratios": {
            "train": cfg.train_ratio,
            "val": cfg.val_ratio,
            "test": cfg.test_ratio,
        },
        "tolerance": plan.tolerance,
        "tolerance_mode": plan.diagnostics["tolerance_mode"],
        "largest_group_share": plan.largest_group_share,
        "min_holdout_groups": cfg.min_holdout_groups,
        "grouping": plan.grouping,
        "class_coverage_moves": plan.diagnostics["class_coverage_moves"],
        "negatives": _negatives_summary(plan.splits),
        "dataset": {
            "n_records": len(plan.labeled),
            "n_guides": int(plan.labeled["guide_id"].nunique()),
            "n_unique_guide_seqs": len(guide_sequences(plan.labeled)),
            "n_groups": int(plan.grouping["n_groups"]),
            "sha256": _frame_sha256(plan.labeled),
        },
        "splits": {},
    }

    for name in SPLIT_NAMES:
        split = plan.splits[name]
        path = write_once_parquet(splits_dir / f"{name}.parquet", split)
        manifest["splits"][name] = {
            "n_records": len(split),
            "n_guides": int(split["guide_id"].nunique()),
            "n_unique_guide_seqs": len(guide_sequences(split)),
            "n_groups": int(plan.grouping["split_n_groups"][name]),
            "positive_rate": float(split["label"].mean()),
            "sha256": sha256_file(path),
        }

    write_once_json(splits_dir / "manifest.json", manifest)


def load_splits(cfg: DataConfig) -> dict[str, pd.DataFrame]:
    """Read split Parquet files and verify manifest, hashes and contract.

    A manifest from an older schema is rejected instead of being interpreted
    with the current rules: silently trusting a stale artifact is how an
    invalid 80/10/10 split survives a protocol change.
    """

    splits_dir = Path(cfg.splits_dir)
    manifest_path = splits_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No existe {manifest_path}; ejecuta prepare_splits o scripts/01_prepare_data.py"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema = manifest.get("schema_version")
    if schema != _SPLIT_SCHEMA_VERSION:
        raise ValueError(
            f"Manifiesto de splits obsoleto o desconocido (schema_version={schema}); "
            f"se esperaba {_SPLIT_SCHEMA_VERSION}. Regenera los artefactos con "
            "scripts/01_prepare_data.py."
        )
    expected_seed = cfg.split_seed if cfg.split_seed is not None else cfg.seed
    if manifest.get("seed") != expected_seed:
        raise ValueError(
            f"Los splits se generaron con seed={manifest.get('seed')} y la config espera "
            f"seed={expected_seed}"
        )

    grouping = manifest.get("grouping")
    if not isinstance(grouping, dict):
        raise ValueError("El manifiesto no declara la agrupación de los splits")
    _check_manifest_grouping(grouping, cfg)

    protocol = manifest.get("protocol")
    if protocol not in {"holdout", "kfold"}:
        raise ValueError(f"Protocolo de splits desconocido: {protocol!r}")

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
        splits[name] = validate_circle_seq(pd.read_parquet(path))

    labeled = pd.concat(splits.values(), ignore_index=True)
    if protocol == "holdout":
        ratios = manifest.get("ratios", {})
        for name in SPLIT_NAMES:
            configured = getattr(cfg, f"{name}_ratio")
            if abs(float(ratios.get(name, -1.0)) - configured) > 1e-9:
                raise ValueError(
                    f"El manifiesto declara {name}={ratios.get(name)} y la config usa "
                    f"{configured}; regenera los splits"
                )
        largest = float(manifest.get("largest_group_share", 0.0))
        expected_tolerance = max(cfg.split_tolerance, largest)
        if abs(float(manifest.get("tolerance", -1.0)) - expected_tolerance) > 1e-9:
            raise ValueError(
                "La tolerancia del manifiesto no coincide con max(split_tolerance, "
                "largest_group_share); el manifiesto fue editado o está obsoleto"
            )
        _check_split_contract(
            labeled,
            splits,
            cfg,
            tolerance=expected_tolerance,
            grouping=grouping,
        )
    else:
        if cfg.folds > 1 and int(manifest.get("k", 0)) != cfg.folds:
            raise ValueError(
                f"El fold se generó con k={manifest.get('k')} y la config usa folds={cfg.folds}"
            )
        _check_common_contract(splits, cfg, grouping, context="fold")
        _check_min_holdout_groups(split_group_counts(labeled, splits, cfg), cfg, context="fold")

    return splits


def _check_manifest_grouping(grouping: dict[str, Any], cfg: DataConfig) -> None:
    if grouping.get("unit") != "guide_seq":
        raise ValueError("El manifiesto no declara la unidad 'guide_seq'; regenera los splits")
    expected_mode = (
        "homology_chromosome"
        if cfg.homology_identity is not None or cfg.holdout_chromosomes
        else "guide"
    )
    if grouping.get("mode") != expected_mode:
        raise ValueError(
            f"El manifiesto agrupa con mode={grouping.get('mode')} y la config espera "
            f"{expected_mode}"
        )
    homology = grouping.get("homology_identity")
    if (homology is None) != (cfg.homology_identity is None) or (
        homology is not None and abs(float(homology) - float(cfg.homology_identity)) > 1e-9
    ):
        raise ValueError(
            f"El manifiesto agrupa con homology_identity={homology} y la config usa "
            f"{cfg.homology_identity}"
        )
    if list(grouping.get("holdout_chromosomes", [])) != list(cfg.holdout_chromosomes):
        raise ValueError("El holdout de cromosomas del manifiesto no coincide con la configuración")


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
            record_ids=split_df["record_id"].tolist(),
            guide_seqs=split_df["guide_seq"].tolist(),
        )

        generator = seeded_generator(cfg.seed, offset=offset)

        loaders[split_name] = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=split_name == "train",
            num_workers=cfg.num_workers,
            generator=generator,
            worker_init_fn=seed_worker,
        )

    return loaders


def generate_synthetic_circle_seq(cfg: DataConfig) -> pd.DataFrame:
    """Build a deterministic synthetic dataset with mismatches, bulges and both labels."""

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
    def __init__(
        self,
        encodings: Any,
        labels: np.ndarray,
        guide_ids: list[str],
        record_ids: list[str],
        guide_seqs: list[str],
    ) -> None:
        self.encodings = {key: torch.as_tensor(value) for key, value in dict(encodings).items()}
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.guide_ids = list(guide_ids)
        self.record_ids = list(record_ids)
        self.guide_seqs = list(guide_seqs)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.labels[index]
        item["guide_id"] = self.guide_ids[index]
        item["record_id"] = self.record_ids[index]
        item["guide_seq"] = self.guide_seqs[index]
        return item
