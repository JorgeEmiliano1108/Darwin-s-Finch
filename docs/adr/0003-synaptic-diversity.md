# Synaptic diversity for C1

## Status

Accepted (Phase 3).

## Context

Pruning alone selects one magnitude-based subnetwork. C1 also needs a
controlled stochastic perturbation that keeps the surviving structure intact
and remains reproducible.

## Decision

`apply_synaptic_diversity(pruned_model, noise_std, mask_ratio, seed)` returns a
copy of the pruned model and applies, only on surviving synapses
(`mask == 1`):

1. Gaussian noise `N(0, noise_std)` to the weight.
2. A Bernoulli diversity mask with drop probability `mask_ratio`.

Non-surviving weights stay zero. Biases, `LayerNorm` parameters and the
classification head are untouched. Randomness comes from a local
`torch.Generator` seeded with the experiment seed, so the result does not
depend on global RNG state. The returned model includes the pruning mask in
its forward pass.

## Consequences

- Diversity is deterministic for a given seed and mask.
- The method returns a copy; C0 and the pruned intermediate are never mutated.
- Diversity masks are persisted next to the pruning masks for provenance.
