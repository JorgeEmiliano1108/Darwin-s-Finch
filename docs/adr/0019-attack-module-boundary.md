# Keep attack.py cohesive until after the experiments

## Status

Accepted (2026-12-18).

## Context

`attack.py` has 1031 lines and 22 top-level functions: token-space attacks
(FGSM, PGD, discrete), split-agnostic training primitives (adversarial and free
ascent), and the content-addressed adversarial cache. `TokenSpace` and its two
adapters already live in `tokenization.py`, so the "token space" half of the
original concern is already extracted.

Two candidate extractions were considered:

- `attack_cache.py`: cache paths, load/store, sidecar verification and result
  reconstruction.
- `token_space.py`: not applicable, already in `tokenization.py`.

## Decision

- Do **not** extract the cache now. Keep `attack.py` as one deep module during
  the experimental freeze.
- Revisit only if one of these falsifiable triggers occurs:
  1. `attack.py` exceeds 1200 lines, or
  2. a second consumer of the cache appears outside `attack`/`adversarial_eval`, or
  3. cache tests exceed 30 % of the module's test runtime.
- If a trigger fires, extract `attack_cache.py` and move the shared result types
  to a small `attack_types.py` to avoid a new cycle.

## Rationale

- The cache is owned by the attack generator (ADR-0011) and its key covers
  attack provenance. Splitting it would require sharing `AttackContext` and
  `AttackResult`, adding a module rather than concentrating complexity.
- The deletion test: removing the cache would push provenance logic into every
  caller; extracting it only moves it.
- The public interface stays small relative to the behaviour, which is the
  definition of a deep module.
- Refactoring a tested, provenance-critical module between the protocol and the
  real experiments adds risk without measurable benefit.

## Consequences

- `attack.py` remains above 1000 lines; the size is documented and bounded by
  the triggers above.
- Token-space concerns stay in `tokenization.py`.
- The decision is revisited after T-701 with the measured line count and test
  runtime.
