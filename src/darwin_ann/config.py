"""Configuration loading and resolution for Darwin-ANN.

The only public entry point is :func:`load_config`. It resolves ``defaults:``
recursively, validates every section and injects the single top-level ``seed``
and ``exp_id`` into the operational configs.

Design notes (ADR-0007):

- Configuration types live here, not in ``data.py`` or ``model.py``.
- ``defaults:`` is a list (or a single string) of sibling YAML files.
- ``seed`` and ``exp_id`` are declared only at the top level.
- Unknown keys are rejected per section.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

_ALLOWED_TOP_LEVEL = {
    "defaults",
    "exp_id",
    "seed",
    "data",
    "model",
    "training",
    "plasticity",
    "attack",
    "negatives",
}
_EXP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_PINNED_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


def validate_exp_id(exp_id: str) -> str:
    """Return a filesystem-safe experiment id or raise ``ValueError``."""

    if not isinstance(exp_id, str):
        raise TypeError("exp_id debe ser una cadena")
    candidate = exp_id.strip()
    if not candidate or candidate in {".", ".."} or not _EXP_ID_RE.fullmatch(candidate):
        raise ValueError(
            f"exp_id inválido: {exp_id!r}. Usa letras, dígitos, punto, guion o "
            "guion bajo; no puede empezar por punto ni contener separadores."
        )
    return candidate


@dataclass(frozen=True)
class DataConfig:
    """CIRCLE-Seq loading, splitting and tokenization configuration."""

    raw_dir: Path = Path("data/raw/circle_seq")
    file_glob: str = "*"
    processed_path: Path = Path("data/processed/circle_seq.parquet")
    splits_dir: Path = Path("data/splits")
    max_length: int = 128
    batch_size: int = 32
    seed: int = 42
    split_seed: int | None = None
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    num_workers: int = 0
    split_tolerance: float = 0.03
    relaxed_split_tolerance: bool = False
    min_holdout_groups: int = 2
    target_identity: float | None = 0.9
    homology_identity: float | None = None
    holdout_chromosomes: tuple[str, ...] = ()
    folds: int = 1
    column_map: dict[str, str] = field(default_factory=dict)
    dataset_version: str | None = None
    synthetic: bool = False
    synthetic_guides: int = 40
    synthetic_records_per_guide: int = 5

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
        if self.split_seed is not None and (
            isinstance(self.split_seed, bool)
            or not isinstance(self.split_seed, int)
            or self.split_seed < 0
        ):
            raise ValueError("split_seed debe ser un entero mayor o igual que 0 o None")
        if self.num_workers < 0:
            raise ValueError("num_workers debe ser mayor o igual que 0")
        if self.train_ratio <= 0 or self.val_ratio <= 0 or self.test_ratio <= 0:
            raise ValueError("train_ratio, val_ratio y test_ratio deben ser mayores que 0")
        if abs(self.train_ratio + self.val_ratio + self.test_ratio - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio debe ser 1.0")
        if not 0.0 < self.split_tolerance < 0.5:
            raise ValueError("split_tolerance debe estar en (0, 0.5)")
        if not isinstance(self.relaxed_split_tolerance, bool):
            raise TypeError("relaxed_split_tolerance debe ser booleano")
        if (
            isinstance(self.min_holdout_groups, bool)
            or not isinstance(self.min_holdout_groups, int)
            or self.min_holdout_groups < 1
        ):
            raise ValueError("min_holdout_groups debe ser un entero mayor o igual que 1")
        if self.target_identity is not None and not 0.0 < self.target_identity <= 1.0:
            raise ValueError("target_identity debe estar en (0, 1] o ser None")
        if self.homology_identity is not None and not 0.5 <= self.homology_identity <= 1.0:
            raise ValueError("homology_identity debe estar en [0.5, 1.0]")
        object.__setattr__(self, "holdout_chromosomes", tuple(self.holdout_chromosomes))
        if any(not isinstance(chrom, str) or not chrom for chrom in self.holdout_chromosomes):
            raise ValueError("holdout_chromosomes no admite valores vacíos")
        if len(set(self.holdout_chromosomes)) != len(self.holdout_chromosomes):
            raise ValueError("holdout_chromosomes no admite duplicados")
        if not 1 <= self.folds <= 10:
            raise ValueError("folds debe estar entre 1 y 10")
        if self.synthetic_guides < 3:
            raise ValueError("synthetic_guides debe ser al menos 3")
        if self.synthetic_records_per_guide < 2:
            raise ValueError("synthetic_records_per_guide debe ser al menos 2")
        if not isinstance(self.column_map, dict):
            raise TypeError("column_map debe ser un mapeo")
        for source, target in self.column_map.items():
            if not isinstance(source, str) or not isinstance(target, str):
                raise TypeError("column_map debe mapear cadenas a cadenas")
            if not source or not target:
                raise ValueError("column_map no admite claves o valores vacíos")
        if self.dataset_version is not None and not self.dataset_version.strip():
            raise ValueError("dataset_version no puede estar vacío")


@dataclass(frozen=True)
class ModelConfig:
    """C0 classifier configuration."""

    model_id: str = "zhihan1996/DNABERT-2-117M"
    revision: str | None = "7bce263b15377fc15361f52cfab88f8b586abda0"
    num_labels: int = 2
    dropout: float = 0.1
    freeze_embeddings: bool = False

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ValueError("model_id no puede estar vacío")
        if not _PINNED_REVISION_RE.fullmatch(self.revision or ""):
            raise ValueError("revision debe ser un commit SHA de 40 caracteres")
        if self.num_labels < 2:
            raise ValueError("num_labels debe ser al menos 2")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout debe estar en [0, 1)")


_LEGACY_MODEL_FIELDS = frozenset({"use_mock", "mock_vocab_size", "mock_hidden_size"})


def model_config_from_payload(payload: Mapping[str, object]) -> ModelConfig:
    """Build a ``ModelConfig`` from a run-manifest payload.

    Manifests written before ADR-0025 still carry the retired mock fields;
    those are ignored. Any other unknown field is an error, so a corrupted
    manifest still fails closed instead of being silently reinterpreted.
    """

    if not isinstance(payload, Mapping):
        raise ValueError("config.model debe ser un mapeo")
    known = {item.name for item in fields(ModelConfig)}
    unknown = set(payload) - known - _LEGACY_MODEL_FIELDS
    if unknown:
        raise ValueError(f"Campos de modelo desconocidos: {sorted(unknown)}")
    return ModelConfig(**{key: value for key, value in payload.items() if key in known})


@dataclass(frozen=True)
class TrainConfig:
    """Fine-tuning configuration and run layout."""

    results_dir: Path = Path("results/runs")
    weights_dir: Path = Path("models/c0")
    exp_id: str = "EXP-001"
    lr: float = 3e-5
    weight_decay: float = 0.01
    optimizer: str = "adamw"
    epochs: int = 5
    patience: int = 2
    min_delta: float = 0.0
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    use_amp: bool = True
    seed: int = 42
    device: str = "auto"
    overwrite: bool = False
    tokenizer_dir: Path | None = None
    adversarial: bool = False
    adv_attack: str = "fgsm"
    adv_epsilon: float = 0.01
    adv_iterations: int = 1
    adv_steps: int = 3
    adv_beta: float = 1.0
    sam: bool = False
    sam_rho: float = 0.05

    def __post_init__(self) -> None:
        object.__setattr__(self, "results_dir", Path(self.results_dir))
        object.__setattr__(self, "weights_dir", Path(self.weights_dir))
        if self.tokenizer_dir is not None:
            object.__setattr__(self, "tokenizer_dir", Path(self.tokenizer_dir))
        object.__setattr__(self, "exp_id", validate_exp_id(self.exp_id))

        if self.lr < 0:
            raise ValueError("lr debe ser mayor o igual que 0")
        if self.weight_decay < 0:
            raise ValueError("weight_decay debe ser mayor o igual que 0")
        if self.optimizer != "adamw":
            raise ValueError("optimizer debe ser 'adamw'")
        if self.epochs < 1:
            raise ValueError("epochs debe ser al menos 1")
        if self.patience < 1:
            raise ValueError("patience debe ser al menos 1")
        if self.min_delta < 0:
            raise ValueError("min_delta debe ser mayor o igual que 0")
        if self.adv_attack not in {"fgsm", "pgd", "freelb", "adfar"}:
            raise ValueError("adv_attack debe ser 'fgsm', 'pgd', 'freelb' o 'adfar'")
        if not 0.0 <= self.adv_epsilon <= 1.0:
            raise ValueError("adv_epsilon debe estar en [0, 1]")
        if self.adv_iterations < 1:
            raise ValueError("adv_iterations debe ser al menos 1")
        if self.adv_attack == "fgsm" and self.adv_iterations != 1:
            raise ValueError("fgsm solo admite adv_iterations=1")
        if self.adv_attack == "freelb" and self.adv_steps < 2:
            raise ValueError("freelb requiere adv_steps >= 2")
        if self.adv_beta < 0:
            raise ValueError("adv_beta debe ser mayor o igual que 0")
        if not 0.0 < self.sam_rho < 1.0:
            raise ValueError("sam_rho debe estar en (0, 1)")
        if not 0.0 <= self.warmup_ratio <= 1.0:
            raise ValueError("warmup_ratio debe estar en [0, 1]")
        if self.grad_clip <= 0:
            raise ValueError("grad_clip debe ser mayor que 0")
        if self.seed < 0:
            raise ValueError("seed debe ser mayor o igual que 0")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device debe ser 'auto', 'cpu' o 'cuda'")


@dataclass(frozen=True)
class PlasticityConfig:
    """C1 pruning and synaptic-diversity configuration."""

    sparsity: float = 0.30
    schedule: str = "magnitude"
    noise_std: float = 0.01
    mask_ratio: float = 0.1
    recovery_epochs: int = 1
    source_exp_id: str | None = None
    source_weights_dir: Path = Path("models/c0")
    homeostasis: bool = False
    homeostasis_coefficient: float = 0.1
    homeostasis_target_mean: float = 0.0
    homeostasis_target_variance: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_weights_dir", Path(self.source_weights_dir))
        if self.source_exp_id is not None:
            object.__setattr__(self, "source_exp_id", validate_exp_id(self.source_exp_id))
        if not 0.0 <= self.sparsity <= 0.9:
            raise ValueError("sparsity debe estar en [0, 0.9]")
        if not self.schedule:
            raise ValueError("schedule no puede estar vacío")
        if self.noise_std < 0:
            raise ValueError("noise_std debe ser mayor o igual que 0")
        if not 0.0 <= self.mask_ratio <= 1.0:
            raise ValueError("mask_ratio debe estar en [0, 1]")
        if self.recovery_epochs < 0:
            raise ValueError("recovery_epochs debe ser mayor o igual que 0")
        if not 0.0 <= self.homeostasis_coefficient <= 1.0:
            raise ValueError("homeostasis_coefficient debe estar en [0, 1]")
        if self.homeostasis_target_variance <= 0:
            raise ValueError("homeostasis_target_variance debe ser mayor que 0")


@dataclass(frozen=True)
class AttackConfig:
    """Attack matrix and adversarial cache configuration."""

    attack: str = "fgsm"
    epsilon: tuple[float, ...] = (0.01, 0.05, 0.10)
    iterations: tuple[int, ...] = (1,)
    results_dir: Path = Path("results/adversarial")
    source_exp_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "epsilon", tuple(float(value) for value in self.epsilon))
        object.__setattr__(self, "iterations", tuple(int(value) for value in self.iterations))
        object.__setattr__(self, "results_dir", Path(self.results_dir))
        if self.source_exp_id is not None:
            object.__setattr__(self, "source_exp_id", validate_exp_id(self.source_exp_id))
        if self.attack not in {"fgsm", "pgd"}:
            raise ValueError("attack debe ser 'fgsm' o 'pgd'")
        if not self.epsilon or any(not 0.0 <= value <= 1.0 for value in self.epsilon):
            raise ValueError("epsilon debe contener valores en [0, 1]")
        if not self.iterations or any(value < 1 for value in self.iterations):
            raise ValueError("iterations debe contener enteros >= 1")
        if self.attack == "fgsm" and any(value != 1 for value in self.iterations):
            raise ValueError("fgsm solo admite iterations=1")


@dataclass(frozen=True)
class NegativePolicyConfig:
    """How to derive label-0 examples from a positives-only source (ADR-0020)."""

    enabled: bool = False
    strategy: str = "cross_guide"
    ratio: float = 1.0
    seed: int | None = None
    mutations: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("negatives.enabled debe ser booleano")
        if self.strategy not in {"cross_guide", "shuffle"}:
            raise ValueError("negatives.strategy debe ser 'cross_guide' o 'shuffle'")
        if not 0.0 < self.ratio <= 10.0:
            raise ValueError("negatives.ratio debe estar en (0, 10]")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0
        ):
            raise ValueError("negatives.seed debe ser un entero mayor o igual que 0")
        if isinstance(self.mutations, bool) or not isinstance(self.mutations, int):
            raise TypeError("negatives.mutations debe ser un entero")
        if self.mutations < 0:
            raise ValueError("negatives.mutations no puede ser negativo")


@dataclass(frozen=True)
class AppConfig:
    """Resolved configuration for a single experiment."""

    data: DataConfig
    model: ModelConfig
    training: TrainConfig
    plasticity: PlasticityConfig | None = None
    attack: AttackConfig | None = None
    negatives: NegativePolicyConfig | None = None
    exp_id: str = "EXP-001"
    seed: int = 42
    source_path: Path = Path("<unknown>")

    def __post_init__(self) -> None:
        object.__setattr__(self, "exp_id", validate_exp_id(self.exp_id))
        object.__setattr__(self, "source_path", Path(self.source_path))
        if self.data.seed != self.seed:
            raise ValueError("data.seed debe coincidir con seed de nivel superior")
        if self.training.seed != self.seed:
            raise ValueError("training.seed debe coincidir con seed de nivel superior")
        if self.training.exp_id != self.exp_id:
            raise ValueError("training.exp_id debe coincidir con exp_id de nivel superior")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-friendly resolved configuration."""

        payload: dict[str, Any] = {
            "exp_id": self.exp_id,
            "seed": self.seed,
            "data": _dump(asdict(self.data)),
            "model": _dump(asdict(self.model)),
            "training": _dump(asdict(self.training)),
        }
        if self.plasticity is not None:
            payload["plasticity"] = _dump(asdict(self.plasticity))
        if self.attack is not None:
            payload["attack"] = _dump(asdict(self.attack))
        if self.negatives is not None:
            payload["negatives"] = _dump(asdict(self.negatives))
        return payload


def load_config(path: str | Path) -> AppConfig:
    """Load a YAML experiment config, resolving ``defaults:`` recursively."""

    source = Path(path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"No existe el fichero de configuración: {source}")

    merged = _load_with_defaults(source, stack=())

    unknown = sorted(set(merged) - _ALLOWED_TOP_LEVEL)
    if unknown:
        raise ValueError(f"Claves desconocidas en {source}: {unknown}")

    seed = merged.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed debe ser un entero >= 0 en {source}")
    exp_id = validate_exp_id(merged.get("exp_id", "EXP-001"))

    for section in ("data", "training"):
        payload = merged.get(section)
        if isinstance(payload, dict):
            if "seed" in payload:
                raise ValueError(
                    f"{section}.seed no está permitido; declara una sola seed "
                    f"en el nivel superior de {source}"
                )
            if "exp_id" in payload:
                raise ValueError(
                    f"{section}.exp_id no está permitido; declara exp_id en el "
                    f"nivel superior de {source}"
                )

    data_payload = _section(merged, "data", required=True)
    model_payload = _section(merged, "model", required=True)
    training_payload = _section(merged, "training", required=True)

    if "batch_size" in training_payload:
        raise ValueError(f"training.batch_size se movió a data.batch_size; corrígelo en {source}")

    data = _build(DataConfig, data_payload, "data", seed=seed)
    model = _build(ModelConfig, model_payload, "model")
    training = _build(
        TrainConfig,
        training_payload,
        "training",
        seed=seed,
        exp_id=exp_id,
    )

    plasticity = None
    if "plasticity" in merged:
        plasticity = _build(
            PlasticityConfig,
            _section(merged, "plasticity", required=True),
            "plasticity",
        )

    attack = None
    if "attack" in merged:
        attack = _build(
            AttackConfig,
            _section(merged, "attack", required=True),
            "attack",
        )

    negatives = None
    if "negatives" in merged:
        negatives = _build(
            NegativePolicyConfig,
            _section(merged, "negatives", required=True),
            "negatives",
        )

    return AppConfig(
        data=data,
        model=model,
        training=training,
        plasticity=plasticity,
        attack=attack,
        negatives=negatives,
        exp_id=exp_id,
        seed=seed,
        source_path=source,
    )


def _load_with_defaults(path: Path, *, stack: tuple[Path, ...]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in stack:
        chain = " -> ".join(str(item) for item in (*stack, resolved))
        raise ValueError(f"Ciclo en defaults: {chain}")

    payload = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"El YAML {resolved} debe contener un mapeo")

    defaults = payload.pop("defaults", [])
    if isinstance(defaults, str):
        defaults = [defaults]
    if not isinstance(defaults, list) or not all(isinstance(item, str) for item in defaults):
        raise ValueError(f"defaults debe ser una cadena o una lista de cadenas en {resolved}")

    merged: dict[str, Any] = {}
    for name in defaults:
        base_path = _resolve_default(resolved.parent, name)
        merged = _deep_merge(
            merged,
            _load_with_defaults(base_path, stack=(*stack, resolved)),
        )

    return _deep_merge(merged, payload)


def _resolve_default(parent: Path, name: str) -> Path:
    candidate = Path(name).expanduser()
    if not candidate.is_absolute():
        candidate = parent / candidate
    candidates = (
        [candidate]
        if candidate.suffix
        else [candidate.with_suffix(".yaml"), candidate.with_suffix(".yml")]
    )
    for option in candidates:
        if option.exists():
            return option.resolve()
    tried = ", ".join(str(option) for option in candidates)
    raise FileNotFoundError(f"No se encontró el default '{name}'. Probado: {tried}")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _section(
    payload: dict[str, Any],
    name: str,
    *,
    required: bool,
) -> dict[str, Any]:
    value = payload.get(name)
    if value is None:
        if required:
            raise ValueError(f"Falta la sección '{name}' en la configuración")
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"La sección '{name}' debe ser un mapeo")
    return value


def _build(cls: type, payload: dict[str, Any], name: str, **extra: Any) -> Any:
    allowed = {item.name for item in fields(cls)}
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"Claves desconocidas en la sección '{name}': {unknown}")
    return cls(**payload, **extra)


def _dump(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _dump(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dump(item) for item in value]
    return value
