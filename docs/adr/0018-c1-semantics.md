# C1 is a family identified by its active mechanisms

## Status

Accepted (2026-12-18).

## Context

The name `C1` means different things in the thesis and in the code:

- `src/darwin_ann/c1.py` builds C1 as structural pruning plus synaptic
  diversity, with optional recovery fine-tuning. Homeostasis exists in
  `plasticity.py` but is optional, and TTA/OOD and the ensemble are separate
  runtime modules.
- The thesis describes C1 as the complete Darwin-Finch model: pruning,
  diversity, homeostasis, TTA/OOD and a three-model ensemble.

A reader cannot tell which mechanisms a given `C1` artifact contains, and an
ablation such as "C1 without homeostasis" is ambiguous if the base C1 may
already lack it.

## Decision

- `C1` is a **family**, not a single model. A C1 artifact is defined by the set
  of active mechanisms recorded in its manifest and sidecar.
- Canonical labels:
  - `C1.0`: structural pruning + synaptic diversity (+ optional recovery).
  - `C1.1`: `C1.0` + homeostasis.
  - `C1.2`: `C1.1` + selective TTA/OOD.
  - `C1.3`: `C1.2` + ensemble of three models. This is "Darwin-Finch completo"
    in the thesis.
- An unqualified `C1` in an experiment is only valid if its label is declared;
  the final evaluation must use `C1.3` to answer H1-H3.
- Ablations are named `C1−<mechanism>` and are generated from one base
  configuration, each disabling exactly one mechanism (`ablations.py`).
- Every run must record the active mechanisms. Missing metadata means the
  artifact cannot be compared with another C1.

## Consequences

- Existing `C1` artifacts are `C1.0` or `C1.1` depending on their
  `homeostasis` flag; the label is now explicit.
- The thesis and `CONTEXT.md` use the same labels, so "C1" in a table always
  resolves to a numbered level.
- Ablations become comparable: the base condition and each ablation differ in
  exactly one mechanism.
- The sidecar schema must add the mechanism flags when the next C1 artifact is
  written; old artifacts remain readable but are labelled by their fields.
