# Structural pruning for C1

## Status

Accepted (Phase 3).

## Context

C1 must be a structurally pruned C0 that keeps the classification interface.
Pruning must be reproducible, persisted, and must not mutate the C0 checkpoint
used for clean and adversarial baselines.

## Decision

`apply_structural_pruning(model, sparsity, schedule="magnitude")` returns a
copy of C0 with global magnitude pruning over eligible linear layers.

- Eligible layers are the encoder linears. For DNABERT-2 this means
  `bert.encoder.layer.{1..11}`; embeddings, `LayerNorm`, biases and the
  classification head are excluded. The mock adapter prunes its single
  encoder linear so the pipeline stays testable.
- The global threshold is chosen so exactly `floor(sparsity * N)` eligible
  weights are zeroed, with deterministic ordering for ties.
- Each eligible `nn.Linear` is replaced by `MaskedLinear`, which computes
  `F.linear(x, weight * mask, bias)` during the forward pass.
- Masks are boolean tensors keyed by the original module name and persisted as
  `pruning_masks.pt`. The C1 checkpoint stores the wrapped weights, so inference
  is equivalent to applying `weight * mask`.
- `sparsity` is in `[0, 0.9]`; only `schedule="magnitude"` is accepted for now.
- C0 is never mutated: pruning starts from a deep copy.

## Consequences

- C1 has a different state-dict shape (`mask` buffers) and is loaded with the
  C1 loader, not HuggingFace `from_pretrained`.
- Recovery fine-tuning cannot unprune weights: the mask is part of the forward
  computation.
- Tests cover exclusions, mask persistence, forward shape and no mutation.
