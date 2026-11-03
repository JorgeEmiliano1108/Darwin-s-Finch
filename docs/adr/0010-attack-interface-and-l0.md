# Attack interface, L0 semantics and native token PGD

## Status

Accepted (Phase 2).

## Context

`ARCHITECTURE.md` described `Attack` as two functions that returned an untyped
dict, left the tokenizer and cache key under-specified (DT-21), and delegated
PGD to the vendored GenoArmory. That delegation is not executable in this repo:
GenoArmory's `PGD/test.py` imports a `robustness` package that is not in
`requirements.lock`, it expects `PGD/` assets that were never vendored, and it
emits only an aggregate `results.txt`, not the adversarial examples that
`Metrics` and `Plasticity` need.

The attack also has to preserve Phase 1 invariants: deterministic runs,
write-once artifacts, verifiable provenance, and no partial JSON.

## Decision

`Attack` is a deep module with one external seam, `TokenSpace`, and a small
public interface:

```python
AttackContext(model, token_space, model_hash, split_hash, max_length, ...)
AttackResult(clean_input_ids, adv_input_ids, attention_mask, logits, preds, labels, ...)
run_fgsm_attack(loader, context, *, epsilon, seed) -> AttackResult
run_pgd_attack(loader, context, *, epsilon, iterations, seed) -> AttackResult
run_attack(loader, context, *, attack, epsilon, iterations, seed) -> AttackResult
```

`TokenSpace` exposes `identity`, `candidate_ids`, `pad_token_id`,
`is_special` and `decode`. Two adapters satisfy it:
`ACGTTokenSpace` (the mock) and `HFTokenSpace` (DNABERT-2). Attacks only
substitute ids in `candidate_ids` and only at positions whose current id is also
a candidate. This keeps `[PAD]`, `[CLS]`, `[SEP]`, `[UNK]` and aligned gaps
(`-`) untouched, and prevents a multi-base BPE token from being replaced by a
single base.

### L0 semantics

`epsilon` is an L0 budget, not a continuous norm. For each example:

```text
L_eligible = # positions with attention_mask=1 and a candidate token
k          = max(1, floor(epsilon * L_eligible))   if epsilon > 0
k          = 0                                      if epsilon = 0
```

FGSM computes `loss = CE(f(x), y)`, captures the gradient at the embedding
output, and scores each candidate `v` at position `i` as
`grad_i · (E[v] - E[x_i])`. It selects the `k` positions with the largest best
score and writes the best *different* candidate at each. PGD repeats that step
from the current adversarial sequence and projects back into the L0 ball around
the clean sequence: after each step only the `k` selected positions may differ
from clean. PGD with `iterations=1` is exactly FGSM.

### Cache

Adversarial artifacts live in `results/adversarial/{cache_key}.pt` with a
sidecar `{cache_key}.json`. The key is the SHA-256 of a canonical JSON payload
containing:

```text
schema_version, model_hash, model_id, model_revision, token_space.identity,
max_length, split_name, split_hash, attack, epsilon, iterations, seed
```

`exp_id` is deliberately not part of the key: the same model, split and attack
must reuse one artifact across experiments. The sidecar records the artifact
SHA-256; a mismatch or an orphan `.pt` is an error, never a silent recompute.
The `.pt` is written atomically with `write_once`, and the payload excludes
wall-clock time so re-running a cached key cannot create a collision.

### Scope

Attacks run only on the `test` split. `AttackContext` rejects any other split
name. ASR, Adv AUC and Delta AUC stay in the `Metrics` phase; `Attack` returns
clean and adversarial tensors only.

## Considered options

- **Vendor GenoArmory PGD.** Rejected: missing `robustness` dependency, missing
  subprocess assets, aggregate-only output, and a different L0 interpretation.
- **Continuous FGSM (`x + epsilon * sign(g)`).** Rejected: inputs are discrete
  token ids; a continuous perturbation has no valid DNA interpretation.
- **Include `exp_id` in the cache key.** Rejected: it would duplicate identical
  artifacts and break reuse across C0/C1 experiments.

## Consequences

- `tests/test_attack.py` covers FGSM, PGD, special/gap preservation,
  determinism, cache hits, tampering and incomplete caches through the public
  interface.
- `scripts/04_run_attacks.py` runs the configured `(epsilon, iterations)`
  matrix against a fine-tuned C0 and reports cache keys and hit/miss status.
- A real DNABERT-2 PGD run is possible without GenoArmory, but only single-base
  token positions are attacked; multi-base BPE positions are out of scope for
  the L0 budget.
