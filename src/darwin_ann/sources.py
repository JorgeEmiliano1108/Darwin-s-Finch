"""Adapters from public CIRCLE-Seq tables to the project data contract.

A source yields positives with real coordinates; it never invents negatives.
The negative-class policy belongs to the training protocol (T-105).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from darwin_ann.data import REQUIRED_COLUMNS, observed_mismatches, validate_circle_seq


class DatasetSource(Protocol):
    """Minimal interface of an external dataset adapter."""

    name: str
    version: str
    license: str

    def read(self, path: str | Path) -> pd.DataFrame:
        """Return a frame that already satisfies the project contract."""


@dataclass(frozen=True)
class CircleSeqSupplementarySource:
    """Tsai et al. (2017) Supplementary Table 2: detected CIRCLE-Seq sites.

    The table is a list of cleaved sites (positives) with chromosome, 1-based
    start, strand, an aligned 23-nt off-target sequence (PAM included) and the
    23-nt target sequence (20-nt protospacer + NGG). The adapter trims the PAM,
    keeps the protospacer alignment and drops the intended on-target rows.
    """

    name: str = "tsai-2017-supplementary-table-2"
    version: str = "2026-12-18"
    license: str = "Sin licencia explícita declarada; uso académico"
    sheet: str = "circleSeq"
    exclude_on_target: bool = True

    def read(self, path: str | Path) -> pd.DataFrame:
        frame = pd.read_excel(Path(path), sheet_name=self.sheet, header=0)
        return normalize_circle_seq_table(frame, exclude_on_target=self.exclude_on_target)


def normalize_circle_seq_table(
    df: pd.DataFrame,
    *,
    exclude_on_target: bool = True,
) -> pd.DataFrame:
    """Map a Tsai-style table to exactly ``REQUIRED_COLUMNS``.

    ``mismatches`` is recomputed from the aligned sequences instead of trusting
    the published ``Distance`` (which also counts bulges). Rows with
    ``Distance == 0`` are the intended on-target sites and are excluded by
    default because they are not off-target examples.
    """

    required = {
        "Chromosome",
        "Start",
        "Strand",
        "Off-target Sequence",
        "Distance",
        "Targetsite",
        "Cell",
        "TargetSequence",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Faltan columnas de CIRCLE-Seq: {missing}")
    if df.empty:
        raise ValueError("La tabla de CIRCLE-Seq está vacía")

    work = df.copy()
    work = work[work["Off-target Sequence"].notna() & work["TargetSequence"].notna()]
    if exclude_on_target:
        work = work[work["Distance"].astype(int) > 0]
    if work.empty:
        raise ValueError("No quedan sitios off-target tras excluir el on-target")

    guide = work["TargetSequence"].astype(str).str.upper().str.strip().str[:20]
    target = work["Off-target Sequence"].astype(str).str.upper().str.strip().str[:20]
    if (guide.str.len() != 20).any() or (target.str.len() != 20).any():
        raise ValueError("Las secuencias deben tener al menos 20 nt tras recortar la PAM")

    chromosome = work["Chromosome"].astype(str).str.strip()
    normalized_chrom = chromosome.map(
        lambda value: value if value.lower().startswith("chr") else f"chr{value}"
    )
    bulge = target.map(lambda value: "DNA" if "-" in value else "none")

    rows = pd.DataFrame(
        {
            "record_id": [f"CS-{index:06d}" for index in range(len(work))],
            "guide_id": (work["Targetsite"].astype(str) + ":" + work["Cell"].astype(str)).values,
            "guide_seq": guide.values,
            "target_seq": target.values,
            "label": 1,
            "chrom": normalized_chrom.values,
            "pos": work["Start"].astype("int64").values,
            "strand": work["Strand"].astype(str).str.strip().values,
            "mismatches": observed_mismatches(guide, target).astype("int16"),
            "bulge_type": bulge.values,
            "source_assay": "CIRCLE-Seq",
        }
    )
    # The same aligned pair can appear at several coordinates; the contract
    # forbids duplicates because they leak between splits.
    rows = rows.drop_duplicates(subset=["guide_seq", "target_seq"], keep="first")
    rows = rows.reset_index(drop=True)
    rows["record_id"] = [f"CS-{index:06d}" for index in range(len(rows))]
    return rows[list(REQUIRED_COLUMNS)]


@dataclass(frozen=True)
class Yan2020BenchmarkSource:
    """Yan et al. (2020) NAR benchmark, Supplementary Table 6 (test set).

    The benchmark merges off-target sites detected by several assays
    (CIRCLE-seq, Digenome-seq, SITE-Seq, GUIDE-seq, HTGTS, ...). One row is one
    predicted or detected off-target sequence for one guide in one cell line,
    so ``source_assay`` records the composite benchmark, not a single wet-lab
    assay (ADR-0023).
    """

    name: str = "yan-2020-nar-benchmark"
    version: str = "2020-11-02"
    license: str = "CC BY 4.0"

    def read(self, path: str | Path) -> pd.DataFrame:
        return normalize_yan2020_table(pd.read_csv(Path(path)))


def normalize_yan2020_table(df: pd.DataFrame) -> pd.DataFrame:
    """Map the Yan et al. (2020) benchmark to exactly ``REQUIRED_COLUMNS``.

    The published sequences are 23 nt (20-nt protospacer plus PAM), so the PAM
    is trimmed. The contract forbids duplicate ``(guide_seq, target_seq)``
    pairs: duplicates are collapsed to one row, a pair is positive if any cell
    line detected it, and ``guide_id`` keeps every contributing cell line.
    When a pair appears at several loci, the first coordinate in a
    deterministic order is kept; the pair identity is the sequence.
    """

    required = {"gRNA", "OTS", "Chr", "Strand", "Start", "Label", "Cell"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Faltan columnas del benchmark NAR 2020: {missing}")
    if df.empty:
        raise ValueError("La tabla del benchmark NAR 2020 está vacía")

    work = df.copy()
    for column in ("gRNA", "OTS"):
        work[column] = work[column].astype(str).str.strip().str.upper()
        invalid_chars = ~work[column].str.fullmatch(r"[ACGT]+")
        if bool(invalid_chars.any()):
            raise ValueError(f"{column} contiene caracteres fuera de ACGT")
        invalid_length = ~work[column].str.len().isin({20, 23})
        if bool(invalid_length.any()):
            lengths = sorted(work.loc[invalid_length, column].str.len().unique().tolist())
            raise ValueError(
                f"{column} debe medir 23 nt (guía + PAM) o 20 nt; longitudes vistas: {lengths}"
            )
        work[column] = work[column].str[:20]

    work = work.rename(columns={"gRNA": "guide_seq", "OTS": "target_seq", "Chr": "chrom"})
    work["label"] = pd.to_numeric(work["Label"], errors="raise")
    if not work["label"].isin([0, 1]).all():
        raise ValueError("label debe ser 0 o 1")
    work["label"] = work["label"].astype("int8")
    work["chrom"] = work["chrom"].astype(str).str.strip()
    work["chrom"] = work["chrom"].map(
        lambda value: value if value.lower().startswith("chr") else f"chr{value}"
    )
    work["pos"] = pd.to_numeric(work["Start"], errors="raise").astype("int64")
    work["strand"] = work["Strand"].astype(str).str.strip()
    if not work["strand"].isin({"+", "-"}).all():
        raise ValueError("strand debe ser '+' o '-'")
    work["cell"] = work["Cell"].astype(str).str.strip()
    if work["cell"].str.len().eq(0).any():
        raise ValueError("Cell no puede estar vacío")

    ordered = work.sort_values(
        ["guide_seq", "target_seq", "label", "chrom", "pos", "strand", "cell"],
        ascending=[True, True, False, True, True, True, True],
        kind="stable",
    )
    grouped = ordered.groupby(["guide_seq", "target_seq"], sort=True)
    frame = pd.DataFrame(
        {
            "label": grouped["label"].max(),
            "chrom": grouped["chrom"].first(),
            "pos": grouped["pos"].first(),
            "strand": grouped["strand"].first(),
            "cells": grouped["cell"].agg(lambda values: "+".join(sorted(set(values)))),
        }
    ).reset_index()
    frame["guide_id"] = frame["guide_seq"] + ":" + frame["cells"]
    frame["record_id"] = [
        "YN-" + hashlib.sha256(f"{guide}|{target}".encode()).hexdigest()[:16]
        for guide, target in zip(frame["guide_seq"], frame["target_seq"], strict=True)
    ]
    frame["mismatches"] = observed_mismatches(frame["guide_seq"], frame["target_seq"]).astype(
        "int16"
    )
    frame["bulge_type"] = "none"
    frame["source_assay"] = "Yan2020-benchmark"
    return validate_circle_seq(frame.loc[:, list(REQUIRED_COLUMNS)])


@dataclass(frozen=True)
class CircleSeqPipelineSource:
    """tsailab/circleseq ``*_identified_matched.txt`` output (e.g. GSE228569).

    The pipeline reports one detected off-target per row with aligned guide and
    target sequences (20-nt protospacer + PAM). Gapped alignments are encoded in
    ``Site_Sequence_Gaps_Allowed`` (target) and ``Realigned_Target_Sequence``
    (guide). The adapter trims the PAM, preserves alignment gaps, and emits the
    project's canonical CIRCLE-Seq contract.
    """

    name: str = "circleseq-pipeline"
    version: str = "1.1"
    license: str = "Fuente original variable; revisar GEO/publicación"

    def read(self, path: str | Path) -> pd.DataFrame:
        raw = pd.read_csv(Path(path), sep="\t")
        return normalize_circle_seq_pipeline(raw)


def normalize_circle_seq_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Map tsailab/circleseq identified_offtargets output to the contract.

    Expected columns (real GSE228569 layout): ``Chromosome``, ``Start``,
    ``Strand``, ``Site_Sequence``, ``Site_Substitution_Number``,
    ``Site_Sequence_Gaps_Allowed``, ``Target_Sequence``,
    ``Realigned_Target_Sequence``, ``Target_site``/``Cell``. The PAM (last 2
    chars of the 20+PAM alignment) is trimmed. Gaps are preserved so the
    contract's bulge rules apply.
    """

    work = df.copy()
    work.columns = [str(c).lstrip("#").strip() for c in work.columns]

    required = {
        "Chromosome",
        "Start",
        "Strand",
        "Site_Sequence",
        "Target_Sequence",
        "Target_site",
    }
    missing = sorted(required - set(work.columns))
    if missing:
        raise ValueError(f"Faltan columnas del pipeline CIRCLE-seq: {missing}")
    if work.empty:
        raise ValueError("La tabla del pipeline CIRCLE-seq está vacía")

    def _pick_target(row: pd.Series) -> str:
        gapped = str(row.get("Site_Sequence_Gaps_Allowed", "") or "").strip()
        plain = str(row.get("Site_Sequence", "") or "").strip()
        realigned = str(row.get("Realigned_Target_Sequence", "") or "").strip()
        has_gapped = bool(gapped) and gapped.lower() != "nan"
        has_plain = bool(plain) and plain.lower() != "nan"
        has_realigned_gap = (
            bool(realigned) and realigned.lower() not in {"nan", "none", ""} and ("-" in realigned)
        )
        # Prefer explicit gapped alignment when it carries a gap, when plain is
        # missing, or when the guide is realigned and the gapped target matches
        # its aligned width (RNA-bulge rows encode the target insertion here).
        if has_gapped and (
            ("-" in gapped)
            or not has_plain
            or (has_realigned_gap and len(gapped) == len(realigned))
        ):
            return gapped
        return plain if has_plain else gapped

    def _pick_guide(row: pd.Series) -> str:
        realigned = str(row.get("Realigned_Target_Sequence", "") or "").strip()
        guide = str(row.get("Target_Sequence", "") or "").strip()
        if realigned and realigned.lower() not in {"nan", "none", ""} and ("-" in realigned):
            return realigned
        return guide

    target_raw = work.apply(_pick_target, axis=1).astype(str).str.upper().str.strip()
    guide_raw = work.apply(_pick_guide, axis=1).astype(str).str.upper().str.strip()

    # Trim PAM (2 chars) from 20+PAM alignments; keep gapped protospacer.
    def _trim_pam(seq: str) -> str:
        if len(seq) < 2:
            return seq
        non_gap = len(seq.replace("-", ""))
        if non_gap <= 20:
            return seq
        # drop last 2 chars (PAM) regardless of gaps
        return seq[:-2]

    guide = guide_raw.map(_trim_pam)
    target = target_raw.map(_trim_pam)

    if (guide.str.len() != target.str.len()).any():
        bad_idx = work.index[guide.str.len() != target.str.len()][0]
        raise ValueError(
            "guide/target alineados con longitudes incompatibles en fila "
            f"{bad_idx}: {guide.at[bad_idx]!r} vs {target.at[bad_idx]!r}"
        )

    chrom = work["Chromosome"].astype(str).str.strip()
    chrom = chrom.map(lambda value: value if value.lower().startswith("chr") else f"chr{value}")
    pos = pd.to_numeric(work["Start"], errors="raise").astype("int64")
    strand = work["Strand"].astype(str).str.strip()
    guide_site = work["Target_site"].astype(str).str.strip()
    cell = work["Cell"].astype(str).str.strip() if "Cell" in work.columns else ""
    guide_id = guide_site.where(
        guide_site.str.len() > 0, cell if isinstance(cell, str) else "guide"
    )

    frame = pd.DataFrame(
        {
            "guide_id": guide_id,
            "guide_seq": guide,
            "target_seq": target,
            "label": 1,
            "chrom": chrom,
            "pos": pos,
            "strand": strand,
            "source_assay": "CIRCLE-Seq",
        }
    )

    # Deterministic record_id from stable locus+sequence identity.
    frame["record_id"] = [
        "CS-"
        + hashlib.sha256(
            f"{r.guide_id}|{r.chrom}|{r.pos}|{r.strand}|{r.guide_seq}|{r.target_seq}".encode()
        ).hexdigest()[:16]
        for r in frame.itertuples(index=False)
    ]
    frame["mismatches"] = observed_mismatches(frame["guide_seq"], frame["target_seq"]).astype(
        "int16"
    )

    def _bulge(row: pd.Series) -> str:
        g_gap = "-" in row["guide_seq"]
        t_gap = "-" in row["target_seq"]
        if g_gap and t_gap:
            raise ValueError("Un alineamiento no puede tener gaps en guía y target")
        if g_gap:
            return "RNA"
        if t_gap:
            return "DNA"
        return "none"

    frame["bulge_type"] = [_bulge(row) for _, row in frame.iterrows()]
    frame = frame.loc[:, list(REQUIRED_COLUMNS)]
    # The pipeline can report the same aligned pair at distinct loci; the
    # contract requires unique (guide_seq,target_seq) pairs, so keep the first
    # deterministic occurrence (by chrom/pos/strand/record_id).
    frame = frame.sort_values(
        ["guide_seq", "target_seq", "chrom", "pos", "strand", "record_id"],
        kind="stable",
    )
    frame = frame.drop_duplicates(subset=["guide_seq", "target_seq"], keep="first")
    return validate_circle_seq(frame.reset_index(drop=True))


@dataclass(frozen=True)
class NegativePolicy:
    """How to derive label-0 examples from a positives-only source (T-105).

    ``cross_guide`` pairs a guide with a mutated off-target sequence of another
    guide and keeps the donor coordinates; ``shuffle`` permutes the bases of a
    positive and keeps its coordinates. Both are *derived* negatives: label 0
    means "not detected as cleaved", not "proven non-cleavable".

    Donors and sources whose target is not exactly 20 ungapped bases are
    excluded: a longer aligned target cannot align to a 20-nt guide, and
    inventing or deleting a base would fabricate sequence. Bulges are therefore
    never inherited by a negative.
    """

    strategy: str = "cross_guide"
    ratio: float = 1.0
    seed: int = 0
    mutations: int = 2

    def __post_init__(self) -> None:
        if self.strategy not in {"cross_guide", "shuffle"}:
            raise ValueError("strategy debe ser 'cross_guide' o 'shuffle'")
        if not 0.0 < self.ratio <= 10.0:
            raise ValueError("ratio debe estar en (0, 10]")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed debe ser un entero mayor o igual que 0")
        if self.mutations < 0:
            raise ValueError("mutations no puede ser negativo")


def generate_negatives(positives: pd.DataFrame, policy: NegativePolicy) -> pd.DataFrame:
    """Return derived negatives with the same contract as the positives."""

    if positives.empty:
        raise ValueError("positives no puede estar vacío")
    missing = sorted(set(REQUIRED_COLUMNS) - set(positives.columns))
    if missing:
        raise ValueError(f"Faltan columnas: {missing}")
    guide_keys = positives["guide_seq"].map(_guide_key)
    if policy.strategy == "cross_guide" and guide_keys.nunique() < 2:
        raise ValueError(
            "La estrategia cross_guide requiere al menos dos secuencias de guía distintas"
        )

    rng = np.random.default_rng(policy.seed)
    compatible = _compatible_target(positives["target_seq"])
    rows: list[dict[str, object]] = []
    for guide_id in sorted(positives["guide_id"].unique()):
        group = positives[positives["guide_id"] == guide_id]
        guide_seq = _clean_guide(str(group["guide_seq"].iloc[0]))
        recipient_key = _guide_key(guide_seq)
        target_count = max(1, round(policy.ratio * len(group)))

        if policy.strategy == "cross_guide":
            pool = positives[(guide_keys != recipient_key) & compatible]
            if pool.empty:
                raise ValueError(
                    f"No hay donantes sin gap para la guía {guide_id}; "
                    "no se pueden derivar negativos"
                )
            donors = pool.iloc[rng.integers(0, len(pool), size=target_count)]
            for _, donor in donors.iterrows():
                target = _mutate(str(donor["target_seq"]), policy.mutations, rng)
                rows.append(
                    _negative_row(
                        guide_id=str(guide_id),
                        guide_seq=guide_seq,
                        target_seq=target,
                        chrom=str(donor["chrom"]),
                        pos=int(donor["pos"]),
                        strand=str(donor["strand"]),
                    )
                )
        else:
            eligible = group[_compatible_target(group["target_seq"])]
            if eligible.empty:
                continue
            sources = eligible.iloc[rng.integers(0, len(eligible), size=target_count)]
            for _, source in sources.iterrows():
                rows.append(
                    _negative_row(
                        guide_id=str(guide_id),
                        guide_seq=guide_seq,
                        target_seq=_shuffle(str(source["target_seq"]), rng),
                        chrom=str(source["chrom"]),
                        pos=int(source["pos"]),
                        strand=str(source["strand"]),
                    )
                )

    frame = pd.DataFrame(rows)
    positive_pairs = set(map(tuple, positives[["guide_seq", "target_seq"]].to_numpy()))
    keep = [
        (row.guide_seq, row.target_seq) not in positive_pairs
        for row in frame.itertuples(index=False)
    ]
    frame = frame[keep]
    frame = frame.drop_duplicates(subset=["guide_seq", "target_seq"], keep="first")
    frame = frame.reset_index(drop=True)
    frame["record_id"] = [
        _negative_record_id(str(guide), str(target))
        for guide, target in zip(frame["guide_seq"], frame["target_seq"], strict=True)
    ]
    frame["mismatches"] = observed_mismatches(frame["guide_seq"], frame["target_seq"]).astype(
        "int16"
    )
    return frame[list(REQUIRED_COLUMNS)]


def build_labeled_dataset(frame: pd.DataFrame, policy: NegativePolicy) -> pd.DataFrame:
    """Add derived negatives to a frame, deriving them only from its positives.

    Existing rows (including real or previously derived negatives) are kept:
    the source table may already carry a label-0 class, and a donor that is
    itself a negative would make the derivation meaningless.
    """

    validated = validate_circle_seq(frame)
    positives = validated[validated["label"] == 1].reset_index(drop=True)
    negatives = generate_negatives(positives, policy)
    combined = pd.concat([validated, negatives], ignore_index=True)
    combined = combined.drop_duplicates(subset=["guide_seq", "target_seq"], keep="first")
    return validate_circle_seq(combined)


def _negative_row(
    *,
    guide_id: str,
    guide_seq: str,
    target_seq: str,
    chrom: str,
    pos: int,
    strand: str,
) -> dict[str, object]:
    return {
        "record_id": "",
        "guide_id": guide_id,
        "guide_seq": guide_seq,
        "target_seq": target_seq,
        "label": 0,
        "chrom": chrom,
        "pos": pos,
        "strand": strand,
        "mismatches": 0,
        "bulge_type": "DNA" if "-" in target_seq else "none",
        "source_assay": "CIRCLE-Seq",
    }


def _compatible_target(target: pd.Series) -> pd.Series:
    """Rows whose target is exactly 20 ungapped bases, so a 20-nt guide aligns."""

    return ~target.str.contains("-", regex=False) & (target.str.len() == 20)


def _guide_key(sequence: str) -> str:
    """Identity of a guide regardless of its alignment gaps or ``guide_id``."""

    return sequence.replace("-", "").upper()


def _negative_record_id(guide_seq: str, target_seq: str) -> str:
    """Content-addressed id: the same pair always gets the same id.

    Partition-local counters (``NEG-000000``) collide across splits, so the
    identity is derived from the pair itself. A repeated pair across
    partitions is a leak and is rejected by the split contract.
    """

    digest = hashlib.sha256(f"{guide_seq}\x1f{target_seq}".encode()).hexdigest()
    return f"NEG-{digest[:16]}"


def _clean_guide(sequence: str) -> str:
    cleaned = sequence.replace("-", "").upper()
    if len(cleaned) != 20:
        raise ValueError(f"La guía debe tener 20 bases sin gaps: {len(cleaned)}")
    return cleaned


def _mutate(target: str, mutations: int, rng: np.random.Generator) -> str:
    bases = list(target.upper())
    positions = [index for index, base in enumerate(bases) if base in "ACGT"]
    if mutations == 0 or not positions:
        return "".join(bases)
    chosen = rng.choice(positions, size=min(mutations, len(positions)), replace=False)
    for position in chosen:
        alternatives = [base for base in "ACGT" if base != bases[position]]
        bases[position] = alternatives[int(rng.integers(0, len(alternatives)))]
    return "".join(bases)


def _shuffle(target: str, rng: np.random.Generator) -> str:
    bases = list(target.upper())
    positions = [index for index, base in enumerate(bases) if base in "ACGT"]
    values = [bases[index] for index in positions]
    permuted = rng.permutation(values)
    for index, value in zip(positions, permuted, strict=True):
        bases[index] = str(value)
    return "".join(bases)
