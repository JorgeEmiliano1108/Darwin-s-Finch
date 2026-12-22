"""Structural pruning, persistent masks and synaptic diversity for C1 (ADR-0001/0003).

The module is pure with respect to its input model: pruning and diversity start
from deep copies. A C1 model wraps eligible ``nn.Linear`` layers with
``MaskedLinear``, so the mask is part of the forward pass and recovery
fine-tuning cannot restore pruned synapses.
"""

from __future__ import annotations

import copy
import io
import math
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from darwin_ann.artifacts import write_once
from darwin_ann.config import PlasticityConfig

_LAYER_RE = re.compile(r"(?:^|\.)encoder\.layer\.(\d+)(?:\.|$)")
_EXCLUDED_NAME_PARTS = (
    "classifier",
    "embedding",
    "pooler",
    "lm_head",
    "score",
)


class MaskedLinear(nn.Module):
    """``nn.Linear`` whose forward multiplies the weight by a persistent mask."""

    def __init__(self, linear: nn.Linear, mask: torch.Tensor) -> None:
        super().__init__()
        if mask.shape != linear.weight.shape:
            raise ValueError(
                f"La máscara tiene forma {tuple(mask.shape)} y el peso {tuple(linear.weight.shape)}"
            )
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = nn.Parameter(linear.weight.detach().clone())
        self.bias = nn.Parameter(linear.bias.detach().clone()) if linear.bias is not None else None
        self.register_buffer("mask", mask.detach().bool().clone().to(self.weight.device))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.linear(inputs, self.weight * self.mask, self.bias)


@dataclass(frozen=True)
class PruningResult:
    """A pruned model plus the masks needed to reproduce it."""

    model: nn.Module
    masks: dict[str, torch.Tensor]
    sparsity: float
    schedule: str
    n_pruned: int
    n_eligible: int

    def __post_init__(self) -> None:
        if not self.masks:
            raise ValueError("masks no puede estar vacío")
        if not 0.0 <= self.sparsity <= 0.9:
            raise ValueError("sparsity debe estar en [0, 0.9]")
        if self.schedule != "magnitude":
            raise ValueError("schedule debe ser 'magnitude'")
        if self.n_eligible <= 0 or not 0 <= self.n_pruned <= self.n_eligible:
            raise ValueError("Conteos de poda inválidos")


@dataclass(frozen=True)
class DiversityResult:
    """A diversified model plus its effective (pruning ∩ diversity) masks."""

    model: nn.Module
    masks: dict[str, torch.Tensor]
    noise_std: float
    mask_ratio: float
    seed: int

    def __post_init__(self) -> None:
        if not self.masks:
            raise ValueError("masks no puede estar vacío")
        if self.noise_std < 0:
            raise ValueError("noise_std debe ser mayor o igual que 0")
        if not 0.0 <= self.mask_ratio <= 1.0:
            raise ValueError("mask_ratio debe estar en [0, 1]")
        if self.seed < 0:
            raise ValueError("seed debe ser mayor o igual que 0")


@dataclass(frozen=True)
class HomeostasisResult:
    """C1 copy with homeostatic activation hooks and their observed state."""

    model: nn.Module
    layers: tuple[str, ...]
    coefficient: float
    target_mean: float
    target_variance: float
    observed: dict[str, dict[str, float]]


@dataclass(frozen=True)
class C1Result:
    """Complete C1 structure before optional recovery fine-tuning."""

    model: nn.Module
    pruning_masks: dict[str, torch.Tensor]
    diversity_masks: dict[str, torch.Tensor]
    sparsity: float
    schedule: str
    noise_std: float
    mask_ratio: float
    seed: int
    n_pruned: int
    n_eligible: int
    homeostasis: HomeostasisResult | None = None


def apply_structural_pruning(
    model: nn.Module,
    *,
    sparsity: float,
    schedule: str = "magnitude",
) -> PruningResult:
    """Return a pruned copy of ``model`` with persistent magnitude masks."""

    if not 0.0 <= sparsity <= 0.9:
        raise ValueError("sparsity debe estar en [0, 0.9]")
    if schedule != "magnitude":
        raise ValueError("schedule debe ser 'magnitude'")

    pruned = copy.deepcopy(model)
    eligible = _eligible_linears(pruned)
    total = sum(module.weight.numel() for _, module in eligible)
    if total == 0:
        raise ValueError("No hay pesos elegibles para podar")

    n_pruned = math.floor(sparsity * total)
    flat_abs = torch.cat([module.weight.detach().abs().reshape(-1) for _, module in eligible])
    prune_flat = torch.zeros(total, dtype=torch.bool, device=flat_abs.device)
    if n_pruned:
        order = torch.argsort(flat_abs, descending=False, stable=True)
        prune_flat[order[:n_pruned]] = True

    masks: dict[str, torch.Tensor] = {}
    offset = 0
    for name, module in eligible:
        size = module.weight.numel()
        keep = ~prune_flat[offset : offset + size].reshape(module.weight.shape)
        masks[name] = keep.detach().cpu()
        offset += size

    wrapped = _wrap_linear_modules(pruned, masks)
    return PruningResult(
        model=wrapped,
        masks=masks,
        sparsity=sparsity,
        schedule=schedule,
        n_pruned=n_pruned,
        n_eligible=total,
    )


def apply_synaptic_diversity(
    pruned: PruningResult,
    *,
    noise_std: float,
    mask_ratio: float,
    seed: int,
) -> DiversityResult:
    """Return a diversified copy of a pruned model (ADR-0003)."""

    if noise_std < 0:
        raise ValueError("noise_std debe ser mayor o igual que 0")
    if not 0.0 <= mask_ratio <= 1.0:
        raise ValueError("mask_ratio debe estar en [0, 1]")
    if seed < 0:
        raise ValueError("seed debe ser mayor o igual que 0")

    diversified = copy.deepcopy(pruned.model)
    masks: dict[str, torch.Tensor] = {}

    for name, module in list(_masked_linears(diversified)):
        pruning_mask = module.mask.bool()
        generator = torch.Generator(device=module.weight.device)
        generator.manual_seed(seed)
        noise = torch.randn(
            module.weight.shape,
            generator=generator,
            device=module.weight.device,
            dtype=module.weight.dtype,
        )
        keep = (
            torch.rand(
                module.weight.shape,
                generator=generator,
                device=module.weight.device,
                dtype=torch.float32,
            )
            >= mask_ratio
        )
        effective = pruning_mask & keep
        new_weight = (module.weight.detach() + noise * noise_std) * effective
        module.weight.data.copy_(new_weight)
        # Diversity is part of the surviving structure: recovery must not
        # resurrect dropped synapses, so the forward mask becomes effective.
        module.mask.copy_(effective)
        masks[name] = effective.detach().cpu()

    return DiversityResult(
        model=diversified,
        masks=masks,
        noise_std=noise_std,
        mask_ratio=mask_ratio,
        seed=seed,
    )


def build_c1(
    model: nn.Module,
    cfg: PlasticityConfig,
    *,
    seed: int,
) -> C1Result:
    """Compose structural pruning, synaptic diversity and optional homeostasis."""

    pruned = apply_structural_pruning(
        model,
        sparsity=cfg.sparsity,
        schedule=cfg.schedule,
    )
    diversified = apply_synaptic_diversity(
        pruned,
        noise_std=cfg.noise_std,
        mask_ratio=cfg.mask_ratio,
        seed=seed,
    )
    homeostasis = None
    final_model = diversified.model
    if cfg.homeostasis:
        homeostasis = apply_homeostasis(
            final_model,
            coefficient=cfg.homeostasis_coefficient,
            target_mean=cfg.homeostasis_target_mean,
            target_variance=cfg.homeostasis_target_variance,
        )
        final_model = homeostasis.model
    return C1Result(
        model=final_model,
        pruning_masks=pruned.masks,
        diversity_masks=diversified.masks,
        sparsity=cfg.sparsity,
        schedule=cfg.schedule,
        noise_std=cfg.noise_std,
        mask_ratio=cfg.mask_ratio,
        seed=seed,
        n_pruned=pruned.n_pruned,
        n_eligible=pruned.n_eligible,
        homeostasis=homeostasis,
    )


def apply_homeostasis(
    model: nn.Module,
    *,
    coefficient: float = 0.1,
    target_mean: float = 0.0,
    target_variance: float = 1.0,
) -> HomeostasisResult:
    """Return a copy whose LayerNorm activations are pulled toward targets.

    Training forwards normalise with the current batch statistics and
    accumulate running statistics in registered buffers. Evaluation forwards
    use those frozen statistics, so logits do not depend on how examples are
    batched or ordered (ADR-0026). The hook is a no-op at ``coefficient=0``
    and tends to full per-unit standardization at ``1``. ``observed`` is
    filled on every forward with the batch statistics of each regulated layer.
    """

    if not 0.0 <= coefficient <= 1.0:
        raise ValueError("coefficient debe estar en [0, 1]")
    if target_variance <= 0:
        raise ValueError("target_variance debe ser mayor que 0")

    regulated = copy.deepcopy(model)
    observed: dict[str, dict[str, float]] = {}

    def _make_hook(index: int, has_state: bool):
        def _hook(module: nn.Module, _inputs: object, output: object) -> object:
            if not isinstance(output, torch.Tensor) or output.dim() < 2:
                return output
            dims = tuple(range(output.dim() - 1))
            mean = output.mean(dim=dims)
            variance = output.var(dim=dims, unbiased=False)
            observed[f"layer_{index}"] = {
                "mean": float(mean.detach().mean().item()),
                "variance": float(variance.detach().mean().item()),
            }
            if coefficient == 0.0:
                return output
            if has_state:
                mean_name, variance_name, count_name = _homeostasis_buffer_names(index)
                running_mean = getattr(regulated, mean_name)
                running_variance = getattr(regulated, variance_name)
                running_count = getattr(regulated, count_name)
                if module.training:
                    with torch.no_grad():
                        n = output.numel() // output.shape[-1]
                        batch_mean = mean.detach().double()
                        batch_variance = variance.detach().double()
                        total = running_count + n
                        delta = batch_mean - running_mean
                        running_mean.add_(delta * (n / total))
                        m2 = (
                            running_variance * running_count
                            + batch_variance * n
                            + delta.pow(2) * running_count * n / total
                        )
                        running_variance.copy_(m2 / total)
                        running_count.copy_(total)
                    stats_mean, stats_variance = mean, variance
                else:
                    stats_mean = running_mean.to(output.dtype)
                    stats_variance = running_variance.to(output.dtype)
            elif module.training:
                stats_mean, stats_variance = mean, variance
            else:
                stats_mean = torch.as_tensor(target_mean, dtype=output.dtype, device=output.device)
                stats_variance = torch.as_tensor(
                    target_variance, dtype=output.dtype, device=output.device
                )
            normalized = (output - stats_mean) / torch.sqrt(stats_variance + 1e-5)
            normalized = normalized * math.sqrt(target_variance) + target_mean
            return output + coefficient * (normalized - output)

        return _hook

    targets: list[tuple[str, nn.Module, int | None]] = []
    for name, module in regulated.named_modules():
        if isinstance(module, nn.LayerNorm):
            targets.append((name, module, int(module.normalized_shape[-1])))
    if not targets:
        activation_types = (nn.Tanh, nn.GELU, nn.ReLU)
        for name, module in regulated.named_modules():
            if isinstance(module, activation_types):
                targets.append((name, module, None))
    if not targets:
        raise ValueError("El modelo no tiene LayerNorm ni activaciones regulables")

    layers: list[str] = []
    for index, (name, module, hidden) in enumerate(targets):
        if hidden is not None:
            mean_name, variance_name, count_name = _homeostasis_buffer_names(index)
            regulated.register_buffer(
                mean_name, torch.full((hidden,), target_mean, dtype=torch.float64)
            )
            regulated.register_buffer(
                variance_name, torch.full((hidden,), target_variance, dtype=torch.float64)
            )
            regulated.register_buffer(count_name, torch.zeros((), dtype=torch.float64))
        module.register_forward_hook(_make_hook(index, has_state=hidden is not None))
        layers.append(name)

    return HomeostasisResult(
        model=regulated,
        layers=tuple(layers),
        coefficient=coefficient,
        target_mean=target_mean,
        target_variance=target_variance,
        observed=observed,
    )


def _homeostasis_buffer_names(index: int) -> tuple[str, str, str]:
    """Return the deterministic state-dict names of one regulated layer."""

    return (
        f"_homeostasis_mean_{index}",
        f"_homeostasis_variance_{index}",
        f"_homeostasis_count_{index}",
    )


def wrap_with_masks(model: nn.Module, masks: dict[str, torch.Tensor]) -> nn.Module:
    """Return a copy of ``model`` with ``MaskedLinear`` layers for ``masks``."""

    copied = copy.deepcopy(model)
    return _wrap_linear_modules(copied, masks)


def save_masks(path: str | Path, masks: dict[str, torch.Tensor]) -> Path:
    """Persist a mask mapping atomically and once."""

    if not masks:
        raise ValueError("masks no puede estar vacío")
    payload = {name: tensor.detach().cpu().bool() for name, tensor in masks.items()}

    def _writer(tmp: Path) -> None:
        # Serialize to memory first: torch's zip archive embeds the file name,
        # so writing directly to the temporary path would change the bytes on
        # every run and defeat write-once idempotency.
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        tmp.write_bytes(buffer.getvalue())

    return write_once(path, _writer)


def load_masks(path: str | Path) -> dict[str, torch.Tensor]:
    """Load and validate a persisted mask mapping."""

    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"No existe el fichero de máscaras: {target}")
    payload = torch.load(target, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"El fichero de máscaras {target} no contiene un mapeo válido")
    if not all(
        isinstance(name, str) and isinstance(value, torch.Tensor) for name, value in payload.items()
    ):
        raise ValueError(f"El fichero de máscaras {target} tiene entradas inválidas")
    return {name: value.bool() for name, value in payload.items()}


def _eligible_linears(model: nn.Module) -> tuple[tuple[str, nn.Linear], ...]:
    linears = [
        (name, module) for name, module in model.named_modules() if isinstance(module, nn.Linear)
    ]
    encoder_layers = [
        (name, module)
        for name, module in linears
        if (match := _LAYER_RE.search(name)) is not None and 1 <= int(match.group(1)) <= 11
    ]
    if encoder_layers:
        return tuple(encoder_layers)

    fallback = [
        (name, module)
        for name, module in linears
        if not any(part in name.lower() for part in _EXCLUDED_NAME_PARTS)
    ]
    if not fallback:
        raise ValueError("No se encontraron capas lineales elegibles para podar")
    return tuple(fallback)


def _masked_linears(model: nn.Module) -> tuple[tuple[str, MaskedLinear], ...]:
    return tuple(
        (name, module) for name, module in model.named_modules() if isinstance(module, MaskedLinear)
    )


def _wrap_linear_modules(
    model: nn.Module,
    masks: dict[str, torch.Tensor],
) -> nn.Module:
    existing = dict(model.named_modules())
    for name, mask in masks.items():
        module = existing.get(name)
        if module is None:
            raise ValueError(f"La máscara {name!r} no corresponde a ningún módulo del modelo")
        if not isinstance(module, nn.Linear):
            raise ValueError(f"El módulo {name!r} no es nn.Linear")
        if module.weight.shape != mask.shape:
            raise ValueError(
                f"La máscara {name!r} tiene forma {tuple(mask.shape)} y el peso "
                f"{tuple(module.weight.shape)}"
            )

    for name, mask in masks.items():
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        linear = parent.get_submodule(child_name)
        setattr(parent, child_name, MaskedLinear(linear, mask))
    return model
