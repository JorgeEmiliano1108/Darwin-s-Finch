"""Token-level adversarial attacks with a content-addressed cache (ADR-0010).

The public interface is intentionally small:

- :class:`AttackContext` carries the model, token-space adapter and the hashes
  that make a cached artifact reproducible.
- :class:`AttackResult` carries clean/adversarial tensors; ASR belongs to the
  ``Metrics`` phase, not here.
- :func:`run_fgsm_attack`, :func:`run_pgd_attack` and :func:`run_attack` are
  the only entry points.

FGSM is a one-step token attack: the embedding gradient scores every allowed
substitution and the best ``k`` positions are changed. PGD repeats that step and
projects the result back into the L0 ball around the clean sequence.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from darwin_ann.artifacts import sha256_file, sha256_json, write_once, write_once_json
from darwin_ann.device import resolve_device
from darwin_ann.tokenization import TokenSpace

CACHE_SCHEMA_VERSION = 2
# The attack-run manifest only references cache keys; its structure is
# independent of the cache payload version.
ATTACK_RUN_SCHEMA_VERSION = 1
ALLOWED_ATTACKS = frozenset({"fgsm", "pgd", "discrete"})


@dataclass(frozen=True)
class AttackContext:
    """Everything an attack needs beyond the data loader.

    ``model_hash`` and ``split_hash`` are supplied by the caller: the attack
    module does not know how weights or splits are stored. They are part of the
    cache key, so a stale or mismatched hash can never reuse another run's
    adversarial examples.
    """

    model: nn.Module
    token_space: TokenSpace
    model_hash: str
    split_hash: str
    max_length: int
    exp_id: str = "unknown"
    source_exp_id: str = "unknown"
    model_id: str = "unknown"
    model_revision: str | None = None
    split_name: str = "test"
    device: str = "auto"
    results_dir: Path = Path("results/adversarial")
    protected_positions: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "results_dir", Path(self.results_dir))
        object.__setattr__(self, "protected_positions", tuple(self.protected_positions))
        if not self.model_hash:
            raise ValueError("model_hash no puede estar vacío")
        if not self.split_hash:
            raise ValueError("split_hash no puede estar vacío")
        if self.max_length <= 0:
            raise ValueError("max_length debe ser mayor que 0")
        if self.split_name != "test":
            raise ValueError("Los ataques solo se ejecutan sobre el split 'test'")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device debe ser 'auto', 'cpu' o 'cuda'")
        if not self.token_space.identity:
            raise ValueError("token_space.identity no puede estar vacío")
        candidates = self.token_space.candidate_ids
        if len(candidates) < 2:
            raise ValueError("token_space necesita al menos dos ids candidatos")
        if len(candidates) != len(set(candidates)):
            raise ValueError("token_space.candidate_ids debe ser único")
        if len(set(self.protected_positions)) != len(self.protected_positions):
            raise ValueError("protected_positions no admite duplicados")
        for position in self.protected_positions:
            if isinstance(position, bool) or not isinstance(position, int):
                raise ValueError("protected_positions debe contener enteros")
            if not 0 <= position < self.max_length:
                raise ValueError(
                    f"protected_positions fuera de rango: {position} "
                    f"no está en [0, {self.max_length})"
                )


@dataclass(frozen=True)
class AttackResult:
    """Clean and adversarial predictions for one (attack, epsilon, iterations)."""

    clean_input_ids: torch.Tensor
    adv_input_ids: torch.Tensor
    attention_mask: torch.Tensor
    clean_logits: torch.Tensor
    adv_logits: torch.Tensor
    clean_preds: torch.Tensor
    adv_preds: torch.Tensor
    labels: torch.Tensor
    attack: str
    epsilon: float
    iterations: int
    seed: int
    runtime_s: float
    cache_key: str
    from_cache: bool = False

    def __post_init__(self) -> None:
        if self.attack not in ALLOWED_ATTACKS:
            raise ValueError(f"attack debe ser uno de {sorted(ALLOWED_ATTACKS)}")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon debe estar en [0, 1]")
        if self.iterations < 1:
            raise ValueError("iterations debe ser >= 1")
        if self.seed < 0:
            raise ValueError("seed debe ser >= 0")
        if not math.isfinite(self.runtime_s) or self.runtime_s < 0:
            raise ValueError("runtime_s debe ser finito y no negativo")

        n_examples, length = self.adv_input_ids.shape
        for name, tensor, shape in (
            ("clean_input_ids", self.clean_input_ids, (n_examples, length)),
            ("attention_mask", self.attention_mask, (n_examples, length)),
            ("clean_logits", self.clean_logits, (n_examples, -1)),
            ("adv_logits", self.adv_logits, (n_examples, -1)),
            ("clean_preds", self.clean_preds, (n_examples,)),
            ("adv_preds", self.adv_preds, (n_examples,)),
            ("labels", self.labels, (n_examples,)),
        ):
            if tensor.dim() != len(shape) or any(
                expected != -1 and actual != expected
                for actual, expected in zip(tensor.shape, shape, strict=True)
            ):
                raise ValueError(f"{name} tiene forma {tuple(tensor.shape)}, esperada {shape}")
        if self.clean_logits.shape[1] != self.adv_logits.shape[1]:
            raise ValueError("clean_logits y adv_logits deben tener el mismo número de clases")

    @property
    def n_examples(self) -> int:
        return int(self.labels.numel())

    @property
    def n_changed(self) -> int:
        changed = self.adv_input_ids != self.clean_input_ids
        return int((changed & self.attention_mask.bool()).sum().item())

    def summary(self) -> dict[str, Any]:
        """Return JSON-friendly metadata without dumping full tensors."""

        return {
            "attack": self.attack,
            "epsilon": self.epsilon,
            "iterations": self.iterations,
            "seed": self.seed,
            "n_examples": self.n_examples,
            "n_changed": self.n_changed,
            "runtime_s": self.runtime_s,
            "cache_key": self.cache_key,
            "from_cache": self.from_cache,
        }


@dataclass(frozen=True)
class AdversarialExamples:
    """The attack inputs needed to evaluate another model on the same examples."""

    clean_input_ids: torch.Tensor
    adv_input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    record_ids: tuple[str, ...]
    guide_seqs: tuple[str, ...]
    attack: str
    epsilon: float
    iterations: int
    seed: int
    cache_key: str
    model_hash: str
    split_hash: str
    artifact_sha256: str

    def __post_init__(self) -> None:
        n_examples, length = self.adv_input_ids.shape
        for name, tensor, shape in (
            ("clean_input_ids", self.clean_input_ids, (n_examples, length)),
            ("attention_mask", self.attention_mask, (n_examples, length)),
            ("labels", self.labels, (n_examples,)),
        ):
            if tuple(tensor.shape) != shape:
                raise ValueError(f"{name} tiene forma {tuple(tensor.shape)}, esperada {shape}")
        for name in ("record_ids", "guide_seqs"):
            values = getattr(self, name)
            if len(values) != n_examples:
                raise ValueError(f"{name} debe tener {n_examples} elementos, tiene {len(values)}")
            if any(not isinstance(value, str) or not value for value in values):
                raise ValueError(f"{name} no admite valores vacíos")
        if self.attack not in ALLOWED_ATTACKS:
            raise ValueError(f"attack debe ser uno de {sorted(ALLOWED_ATTACKS)}")

    @property
    def n_examples(self) -> int:
        return int(self.labels.numel())


def load_cached_examples(
    results_dir: str | Path,
    cache_key: str,
    *,
    expected_model_hash: str | None = None,
    expected_split_hash: str | None = None,
) -> AdversarialExamples:
    """Load a validated cached attack without regenerating it.

    The cache belongs to the model that generated the examples. Callers that
    evaluate a different model (C1) pass the generator hashes so a mismatched
    artifact is rejected instead of silently mixing experiments.
    """

    directory = Path(results_dir)
    artifact = directory / f"{cache_key}.pt"
    manifest = directory / f"{cache_key}.json"
    metadata, payload = _read_cache_entry(artifact, manifest, cache_key=cache_key)

    if expected_model_hash is not None and metadata.get("model_hash") != expected_model_hash:
        raise ValueError(
            f"El artefacto {cache_key} fue generado por otro modelo: "
            f"{metadata.get('model_hash')!r} != {expected_model_hash!r}"
        )
    if expected_split_hash is not None and metadata.get("split_hash") != expected_split_hash:
        raise ValueError(
            f"El artefacto {cache_key} usa otro split: "
            f"{metadata.get('split_hash')!r} != {expected_split_hash!r}"
        )

    for key in ("record_id", "guide_seq"):
        if key not in payload:
            raise ValueError(
                f"El artefacto {cache_key} no transporta {key}; regenera la caché "
                "con la versión actual del esquema"
            )

    return AdversarialExamples(
        clean_input_ids=payload["clean_input_ids"],
        adv_input_ids=payload["adv_input_ids"],
        attention_mask=payload["attention_mask"],
        labels=payload["labels"],
        record_ids=tuple(str(value) for value in payload["record_id"]),
        guide_seqs=tuple(str(value) for value in payload["guide_seq"]),
        attack=str(metadata["attack"]),
        epsilon=float(metadata["epsilon"]),
        iterations=int(metadata["iterations"]),
        seed=int(metadata["seed"]),
        cache_key=cache_key,
        model_hash=str(metadata["model_hash"]),
        split_hash=str(metadata["split_hash"]),
        artifact_sha256=str(metadata["artifact_sha256"]),
    )


def write_attack_run_manifest(
    results_dir: str | Path,
    *,
    exp_id: str,
    source_exp_id: str,
    model_hash: str,
    split_hash: str,
    runs: list[dict[str, Any]],
) -> Path:
    """Persist the attack matrix of one run for downstream evaluation."""

    directory = Path(results_dir) / "attack_runs"
    payload = {
        "schema_version": ATTACK_RUN_SCHEMA_VERSION,
        "exp_id": exp_id,
        "source_exp_id": source_exp_id,
        "model_hash": model_hash,
        "split_hash": split_hash,
        "runs": sorted(
            (
                {
                    "attack": run["attack"],
                    "epsilon": float(run["epsilon"]),
                    "iterations": int(run["iterations"]),
                    "seed": int(run["seed"]),
                    "cache_key": run["cache_key"],
                    "n_examples": int(run["n_examples"]),
                }
                for run in runs
            ),
            key=lambda run: (run["attack"], run["epsilon"], run["iterations"]),
        ),
    }
    return write_once_json(directory / f"{exp_id}.json", payload)


def l0_budget(epsilon: float, eligible: int) -> int:
    """Return ``max(1, floor(epsilon * eligible))``, or 0 without a budget."""

    if eligible <= 0 or epsilon <= 0.0:
        return 0
    return max(1, math.floor(epsilon * eligible))


def attack_cache_key(
    context: AttackContext,
    *,
    attack: str,
    epsilon: float,
    iterations: int,
    seed: int,
) -> str:
    """Return the content-addressed key for one attack configuration."""

    _validate_attack(attack, epsilon, iterations, seed)
    payload: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "model_hash": context.model_hash,
        "model_id": context.model_id,
        "model_revision": context.model_revision,
        "token_space": context.token_space.identity,
        "max_length": context.max_length,
        "split_name": context.split_name,
        "split_hash": context.split_hash,
        "attack": attack,
        "epsilon": float(epsilon),
        "iterations": int(iterations),
        "seed": int(seed),
    }
    if context.protected_positions:
        payload["protected_positions"] = list(context.protected_positions)
    return sha256_json(payload)


def run_fgsm_attack(
    loader: Any,
    context: AttackContext,
    *,
    epsilon: float,
    seed: int,
) -> AttackResult:
    """Run one-step token FGSM."""

    return run_attack(
        loader,
        context,
        attack="fgsm",
        epsilon=epsilon,
        iterations=1,
        seed=seed,
    )


def run_pgd_attack(
    loader: Any,
    context: AttackContext,
    *,
    epsilon: float,
    iterations: int,
    seed: int,
) -> AttackResult:
    """Run iterative token PGD projected onto the L0 budget."""

    return run_attack(
        loader,
        context,
        attack="pgd",
        epsilon=epsilon,
        iterations=iterations,
        seed=seed,
    )


def run_discrete_attack(
    loader: Any,
    context: AttackContext,
    *,
    epsilon: float,
    seed: int,
) -> AttackResult:
    """Run the feasible discrete attack: one step, protected positions fixed."""

    return run_attack(
        loader,
        context,
        attack="discrete",
        epsilon=epsilon,
        iterations=1,
        seed=seed,
    )


def run_attack(
    loader: Any,
    context: AttackContext,
    *,
    attack: str,
    epsilon: float,
    iterations: int = 1,
    seed: int,
) -> AttackResult:
    """Run an attack, reusing a cached artifact when its key already exists."""

    _validate_attack(attack, epsilon, iterations, seed)
    cache_key = attack_cache_key(
        context,
        attack=attack,
        epsilon=epsilon,
        iterations=iterations,
        seed=seed,
    )

    cached = _load_cache(
        context,
        cache_key,
        attack=attack,
        epsilon=epsilon,
        iterations=iterations,
        seed=seed,
    )
    if cached is not None:
        return _result_from_payload(
            cached,
            attack=attack,
            epsilon=epsilon,
            iterations=iterations,
            seed=seed,
            cache_key=cache_key,
            runtime_s=0.0,
            from_cache=True,
        )

    started = time.perf_counter()
    payload = _compute(
        loader,
        context,
        attack=attack,
        epsilon=epsilon,
        iterations=iterations,
        seed=seed,
    )
    runtime_s = time.perf_counter() - started
    _store_cache(context, cache_key, payload)
    return _result_from_payload(
        payload,
        attack=attack,
        epsilon=epsilon,
        iterations=iterations,
        seed=seed,
        cache_key=cache_key,
        runtime_s=runtime_s,
        from_cache=False,
    )


def adversarial_input_ids(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    token_space: TokenSpace,
    *,
    attack: str = "fgsm",
    epsilon: float,
    iterations: int = 1,
    device: str | torch.device = "auto",
) -> torch.Tensor:
    """Return L0-bounded adversarial token ids for one training batch.

    Unlike :class:`AttackContext`, this primitive is split-agnostic: it exists
    for adversarial training on the train loader and never writes a cache.
    """

    _validate_attack(attack, epsilon, iterations, 0)
    if input_ids.dim() != 2:
        raise ValueError("input_ids debe tener forma (batch, length)")
    if attention_mask.shape != input_ids.shape:
        raise ValueError("attention_mask debe tener la forma de input_ids")
    if labels.numel() != input_ids.size(0):
        raise ValueError("labels debe tener un valor por ejemplo")

    resolved = resolve_device(device)
    model.to(resolved)
    was_training = model.training
    model.eval()
    embedding = _embedding_layer(model)
    candidate_ids = tuple(int(value) for value in token_space.candidate_ids)
    if max(candidate_ids) >= embedding.num_embeddings:
        raise ValueError(
            "token_space.candidate_ids contiene ids fuera del embedding del modelo: "
            f"max={max(candidate_ids)} >= {embedding.num_embeddings}"
        )
    candidate_tensor = torch.tensor(candidate_ids, dtype=torch.long, device=resolved)

    clean_ids = input_ids.to(resolved)
    mask = attention_mask.to(resolved)
    targets = labels.to(resolved)
    try:
        with torch.enable_grad():
            if attack == "fgsm":
                _, scores, eligible = _gradient_scores(
                    model,
                    embedding,
                    clean_ids,
                    mask,
                    targets,
                    token_space,
                    candidate_tensor,
                    resolved,
                )
                perturbed, _ = _select_edits(
                    clean_ids,
                    scores,
                    eligible,
                    epsilon,
                    candidate_tensor,
                )
            else:
                perturbed = _pgd_edits(
                    model,
                    embedding,
                    clean_ids,
                    mask,
                    targets,
                    token_space,
                    candidate_tensor,
                    epsilon,
                    iterations,
                    resolved,
                )
    finally:
        model.train(was_training)
    return perturbed.detach().cpu()


def free_adversarial_tokens(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    token_space: TokenSpace,
    *,
    epsilon: float,
    steps: int = 3,
    seed: int = 0,
    device: str | torch.device = "auto",
) -> tuple[torch.Tensor, ...]:
    """Return a free multi-step L0 ascent for FreeLB-style training.

    The ascent starts from a random L0-bounded perturbation and projects back
    to the clean sequence after every step. The returned trajectory feeds the
    averaged-loss objective; it is a token-space adaptation of FreeLB, not a
    literal reimplementation of its embedding-space KL objective.
    """

    _validate_attack("pgd", epsilon, steps, seed)
    if steps < 2:
        raise ValueError("steps debe ser al menos 2")
    if input_ids.dim() != 2:
        raise ValueError("input_ids debe tener forma (batch, length)")
    if attention_mask.shape != input_ids.shape:
        raise ValueError("attention_mask debe tener la forma de input_ids")
    if labels.numel() != input_ids.size(0):
        raise ValueError("labels debe tener un valor por ejemplo")

    resolved = resolve_device(device)
    model.to(resolved)
    was_training = model.training
    model.eval()
    embedding = _embedding_layer(model)
    candidate_ids = tuple(int(value) for value in token_space.candidate_ids)
    if max(candidate_ids) >= embedding.num_embeddings:
        raise ValueError(
            "token_space.candidate_ids contiene ids fuera del embedding del modelo: "
            f"max={max(candidate_ids)} >= {embedding.num_embeddings}"
        )
    candidate_tensor = torch.tensor(candidate_ids, dtype=torch.long, device=resolved)

    clean_ids = input_ids.to(resolved)
    mask = attention_mask.to(resolved)
    targets = labels.to(resolved)
    generator = torch.Generator().manual_seed(seed)
    adversarial = clean_ids.clone()
    eligible = mask.bool() & torch.isin(clean_ids, candidate_tensor)
    for row in range(adversarial.size(0)):
        positions = torch.nonzero(eligible[row], as_tuple=False).flatten()
        if positions.numel() == 0:
            continue
        budget = l0_budget(epsilon, int(positions.numel()))
        chosen = positions[torch.randperm(positions.numel(), generator=generator)[:budget]]
        for position in chosen.tolist():
            alternatives = [
                value for value in candidate_ids if value != int(adversarial[row, position])
            ]
            pick = int(torch.randint(0, len(alternatives), (1,), generator=generator))
            adversarial[row, position] = alternatives[pick]

    trajectory: list[torch.Tensor] = []
    try:
        with torch.enable_grad():
            for _ in range(steps):
                _, scores, current_eligible = _gradient_scores(
                    model,
                    embedding,
                    adversarial,
                    mask,
                    targets,
                    token_space,
                    candidate_tensor,
                    resolved,
                )
                edits, selected = _select_edits(
                    adversarial,
                    scores,
                    current_eligible,
                    epsilon,
                    candidate_tensor,
                )
                proposal = torch.where(selected, edits, clean_ids)
                trajectory.append(proposal.detach().cpu())
                if torch.equal(proposal, adversarial):
                    break
                adversarial = proposal
    finally:
        model.train(was_training)
    return tuple(trajectory)


def _validate_attack(attack: str, epsilon: float, iterations: int, seed: int) -> None:
    if attack not in ALLOWED_ATTACKS:
        raise ValueError(f"attack debe ser uno de {sorted(ALLOWED_ATTACKS)}")
    if not 0.0 <= float(epsilon) <= 1.0:
        raise ValueError("epsilon debe estar en [0, 1]")
    if int(iterations) < 1:
        raise ValueError("iterations debe ser >= 1")
    if int(seed) < 0:
        raise ValueError("seed debe ser >= 0")
    if attack == "fgsm" and int(iterations) != 1:
        raise ValueError("fgsm solo admite iterations=1")
    if attack == "discrete" and int(iterations) != 1:
        raise ValueError("discrete solo admite iterations=1")


def _compute(
    loader: Any,
    context: AttackContext,
    *,
    attack: str,
    epsilon: float,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    model = context.model
    device = resolve_device(context.device)
    model.to(device)
    was_training = model.training
    model.eval()

    embedding = _embedding_layer(model)
    candidate_ids = tuple(int(value) for value in context.token_space.candidate_ids)
    if max(candidate_ids) >= embedding.num_embeddings:
        raise ValueError(
            "token_space.candidate_ids contiene ids fuera del embedding del modelo: "
            f"max={max(candidate_ids)} >= {embedding.num_embeddings}"
        )
    candidate_tensor = torch.tensor(candidate_ids, dtype=torch.long, device=device)

    parts: dict[str, list[torch.Tensor]] = {
        "clean_input_ids": [],
        "adv_input_ids": [],
        "attention_mask": [],
        "clean_logits": [],
        "adv_logits": [],
        "labels": [],
    }
    identities: dict[str, list[str]] = {"record_id": [], "guide_seq": []}

    try:
        with torch.enable_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                if input_ids.dim() != 2:
                    raise ValueError("input_ids debe tener forma (batch, length)")
                record_ids = batch.get("record_id")
                guide_seqs = batch.get("guide_seq")
                if record_ids is None or guide_seqs is None:
                    raise ValueError(
                        "El loader debe aportar record_id y guide_seq para agrupar "
                        "la incertidumbre por guía"
                    )
                if len(record_ids) != input_ids.shape[0] or len(guide_seqs) != input_ids.shape[0]:
                    raise ValueError("record_id y guide_seq deben tener una entrada por ejemplo")
                identities["record_id"].extend(str(value) for value in record_ids)
                identities["guide_seq"].extend(str(value) for value in guide_seqs)

                if attack in {"fgsm", "discrete"}:
                    clean_logits, scores, eligible = _gradient_scores(
                        model,
                        embedding,
                        input_ids,
                        attention_mask,
                        labels,
                        context.token_space,
                        candidate_tensor,
                        device,
                    )
                    if attack == "discrete" and context.protected_positions:
                        protected = torch.tensor(
                            context.protected_positions, dtype=torch.long, device=device
                        )
                        eligible = eligible.clone()
                        eligible[:, protected] = False
                        scores = scores.clone()
                        scores[:, protected, :] = float("-inf")
                    adv_input_ids, _ = _select_edits(
                        input_ids,
                        scores,
                        eligible,
                        epsilon,
                        candidate_tensor,
                    )
                else:
                    clean_logits = _forward_logits(model, input_ids, attention_mask)
                    adv_input_ids = _pgd_edits(
                        model,
                        embedding,
                        input_ids,
                        attention_mask,
                        labels,
                        context.token_space,
                        candidate_tensor,
                        epsilon,
                        iterations,
                        device,
                    )

                adv_logits = _forward_logits(model, adv_input_ids, attention_mask)

                parts["clean_input_ids"].append(input_ids.detach().cpu())
                parts["adv_input_ids"].append(adv_input_ids.detach().cpu())
                parts["attention_mask"].append(attention_mask.detach().cpu())
                parts["clean_logits"].append(clean_logits.detach().cpu())
                parts["adv_logits"].append(adv_logits.detach().cpu())
                parts["labels"].append(labels.detach().cpu())
    finally:
        model.train(was_training)

    if not parts["labels"]:
        raise ValueError("El loader no contiene batches")

    payload: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "attack": attack,
        "epsilon": float(epsilon),
        "iterations": int(iterations),
        "seed": int(seed),
    }
    for name, tensors in parts.items():
        payload[name] = torch.cat(tensors, dim=0)
    for name, values in identities.items():
        payload[name] = values
    return payload


def _pgd_edits(
    model: nn.Module,
    embedding: nn.Embedding,
    clean_input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    token_space: TokenSpace,
    candidate_tensor: torch.Tensor,
    epsilon: float,
    iterations: int,
    device: torch.device,
) -> torch.Tensor:
    adv_input_ids = clean_input_ids.clone()

    for _ in range(iterations):
        _, scores, eligible = _gradient_scores(
            model,
            embedding,
            adv_input_ids,
            attention_mask,
            labels,
            token_space,
            candidate_tensor,
            device,
        )
        edits, selected = _select_edits(
            adv_input_ids,
            scores,
            eligible,
            epsilon,
            candidate_tensor,
        )
        # Project back into the L0 ball around the clean sequence: only the
        # selected positions may differ from clean.
        proposal = torch.where(selected, edits, clean_input_ids)
        if torch.equal(proposal, adv_input_ids):
            break
        adv_input_ids = proposal

    return adv_input_ids


def _gradient_scores(
    model: nn.Module,
    embedding: nn.Embedding,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    token_space: TokenSpace,
    candidate_tensor: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return clean logits, per-position candidate scores and eligibility.

    The score for position ``i`` and candidate ``v`` is
    ``grad_i · (E[v] - E[x_i])``, the first-order effect of that substitution on
    the untargeted cross-entropy loss.
    """

    captured: dict[str, torch.Tensor] = {}

    def _capture(_module: nn.Module, _inputs: Any, output: torch.Tensor) -> torch.Tensor:
        detached = output.detach().requires_grad_(True)
        captured["output"] = detached
        return detached

    handle = embedding.register_forward_hook(_capture)
    try:
        model.zero_grad(set_to_none=True)
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = outputs.loss
        if loss is None:
            loss = F.cross_entropy(outputs.logits, labels)
        embedding_output = captured.get("output")
        if embedding_output is None:
            raise RuntimeError("No se pudo capturar la salida del embedding")
        grad = torch.autograd.grad(loss, embedding_output)[0]
    finally:
        handle.remove()

    weights = embedding.weight.detach()
    current = weights[input_ids]
    candidates = weights[candidate_tensor]
    delta = candidates.unsqueeze(0).unsqueeze(0) - current.unsqueeze(2)
    scores = (grad.detach().unsqueeze(2) * delta).sum(dim=-1)

    candidate_ids = candidate_tensor.unsqueeze(0).unsqueeze(0)
    same_token = input_ids.unsqueeze(-1) == candidate_ids
    scores = scores.masked_fill(same_token, float("-inf"))

    eligible = attention_mask.bool() & torch.isin(input_ids, candidate_tensor)
    scores = scores.masked_fill(~eligible.unsqueeze(-1), float("-inf"))
    return outputs.logits.detach(), scores, eligible


def _select_edits(
    input_ids: torch.Tensor,
    scores: torch.Tensor,
    eligible: torch.Tensor,
    epsilon: float,
    candidate_tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose the best ``k`` substitutions per example.

    Returns the edited ids and a boolean mask of the selected positions. The
    edited ids still contain ``input_ids`` at every unselected position.
    """

    position_scores = scores.max(dim=-1).values
    best_candidate = scores.argmax(dim=-1)
    edited = input_ids.clone()
    selected = torch.zeros_like(eligible)

    counts = [l0_budget(epsilon, int(value)) for value in eligible.sum(dim=1).tolist()]
    max_k = max(counts, default=0)
    if max_k == 0:
        return edited, selected

    k_per_row = torch.tensor(counts, dtype=torch.long, device=input_ids.device)
    masked_scores = position_scores.masked_fill(~eligible, float("-inf"))
    _, top_positions = torch.topk(masked_scores, k=max_k, dim=1)
    ranks = torch.arange(max_k, device=input_ids.device).unsqueeze(0)
    selected.scatter_(1, top_positions, ranks < k_per_row.unsqueeze(1))

    candidate_tokens = candidate_tensor[best_candidate]
    edited[selected] = candidate_tokens[selected]
    return edited, selected


def _forward_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    return outputs.logits.detach()


def _embedding_layer(model: nn.Module) -> nn.Embedding:
    """Return the token embedding module for both mock and HuggingFace models."""

    candidates = [
        (name, module) for name, module in model.named_modules() if isinstance(module, nn.Embedding)
    ]
    if not candidates:
        raise ValueError("El modelo no contiene ningún nn.Embedding")

    for suffix in ("word_embeddings", "tok_embeddings"):
        for name, module in candidates:
            if name.endswith(suffix):
                return module

    for name, module in candidates:
        leaf = name.rsplit(".", 1)[-1]
        if leaf in {"embedding", "embeddings"}:
            return module

    return max(candidates, key=lambda item: item[1].num_embeddings)[1]


def _cache_paths(context: AttackContext, cache_key: str) -> tuple[Path, Path]:
    return (
        context.results_dir / f"{cache_key}.pt",
        context.results_dir / f"{cache_key}.json",
    )


def _load_cache(
    context: AttackContext,
    cache_key: str,
    *,
    attack: str,
    epsilon: float,
    iterations: int,
    seed: int,
) -> dict[str, Any] | None:
    artifact, manifest = _cache_paths(context, cache_key)
    if not artifact.exists() and not manifest.exists():
        return None

    metadata, payload = _read_cache_entry(artifact, manifest, cache_key=cache_key)
    expected = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "attack": attack,
        "epsilon": float(epsilon),
        "iterations": int(iterations),
        "seed": int(seed),
    }
    for key, value in expected.items():
        actual = metadata.get(key) if key == "schema_version" else payload.get(key)
        if actual != value:
            raise ValueError(
                f"El artefacto {artifact} no coincide con la petición en '{key}': "
                f"{actual!r} != {value!r}"
            )
    return payload


def _read_cache_entry(
    artifact: Path,
    manifest: Path,
    *,
    cache_key: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not artifact.exists() or not manifest.exists():
        raise ValueError(
            f"Caché adversarial incompleta para {cache_key}: existen {artifact.exists()=} "
            f"y {manifest.exists()=}"
        )

    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != CACHE_SCHEMA_VERSION:
        raise ValueError("La versión del esquema de caché no coincide")
    if metadata.get("cache_key") != cache_key:
        raise ValueError("El manifiesto de caché no corresponde a su clave")
    if metadata.get("artifact_sha256") != sha256_file(artifact):
        raise ValueError(f"El artefacto {artifact} no coincide con su manifiesto")

    payload = torch.load(artifact, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"El artefacto {artifact} no contiene un mapeo")
    if payload.get("schema_version") != CACHE_SCHEMA_VERSION:
        raise ValueError("La versión del esquema del artefacto no coincide")
    return metadata, payload


def _store_cache(context: AttackContext, cache_key: str, payload: dict[str, Any]) -> None:
    artifact, manifest = _cache_paths(context, cache_key)

    def _writer(path: Path) -> None:
        torch.save(payload, path)

    write_once(artifact, _writer)
    write_once_json(
        manifest,
        {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_key": cache_key,
            "model_id": context.model_id,
            "model_revision": context.model_revision,
            "model_hash": context.model_hash,
            "split_name": context.split_name,
            "split_hash": context.split_hash,
            "token_space": context.token_space.identity,
            "max_length": context.max_length,
            "attack": payload["attack"],
            "epsilon": payload["epsilon"],
            "iterations": payload["iterations"],
            "seed": payload["seed"],
            "n_examples": int(payload["labels"].numel()),
            "artifact": str(artifact),
            "artifact_sha256": sha256_file(artifact),
        },
    )


def _result_from_payload(
    payload: dict[str, Any],
    *,
    attack: str,
    epsilon: float,
    iterations: int,
    seed: int,
    cache_key: str,
    runtime_s: float,
    from_cache: bool,
) -> AttackResult:
    clean_logits = payload["clean_logits"]
    adv_logits = payload["adv_logits"]
    return AttackResult(
        clean_input_ids=payload["clean_input_ids"],
        adv_input_ids=payload["adv_input_ids"],
        attention_mask=payload["attention_mask"],
        clean_logits=clean_logits,
        adv_logits=adv_logits,
        clean_preds=clean_logits.argmax(dim=-1),
        adv_preds=adv_logits.argmax(dim=-1),
        labels=payload["labels"],
        attack=attack,
        epsilon=float(epsilon),
        iterations=int(iterations),
        seed=int(seed),
        runtime_s=float(runtime_s),
        cache_key=cache_key,
        from_cache=from_cache,
    )
