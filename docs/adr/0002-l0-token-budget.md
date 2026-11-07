# L0 token budget for adversarial attacks

## Status

Accepted (Phase 2/3). Interface details refined in ADR-0010.

## Context

DNA inputs are discrete token sequences. A continuous `epsilon` ball has no
valid DNA interpretation. The attack budget must be expressed as a number of
substitutable positions.

## Decision

`epsilon` is a fraction of eligible token positions, not a continuous norm.

```text
L_eligible = positions with attention_mask=1 and a candidate token
k          = max(1, floor(epsilon * L_eligible))  if epsilon > 0
k          = 0                                     if epsilon = 0
```

Only positions whose current token is also a candidate may change. Special
tokens, padding and aligned gaps are never eligible. Approved epsilon values
are `{0.01, 0.05, 0.10}`.

## Consequences

- The same budget definition is used by FGSM and PGD.
- FGSM changes the best `k` positions in one step; PGD projects back into the
  same L0 ball after every iteration.
- The cache key records epsilon and the token-space identity so different
  tokenizations cannot share artifacts.
