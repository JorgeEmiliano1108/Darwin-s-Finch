# Canonical project name: Darwin-Finch

## Status

Accepted (2026-12-18).

## Context

The project appears under five names: `Darwin-Finch` in the thesis,
`Darwin-ANN` in the README, `darwin-ann` as the distribution in
`pyproject.toml`, `darwin_ann` as the importable module, and `Darwin-s-Finch`
as the checkout directory. `CONTEXT.md` does not define the product name, so
each document picks its own. Readers cannot tell whether these are one system
or several, and the thesis and the repository drift apart.

The names have different jobs:

- The **product/model** needs a human name for the thesis, the model card and
  the defense.
- The **distribution** needs a PyPI-valid name (hyphens allowed).
- The **module** needs a Python identifier (no hyphens).
- The **checkout directory** is an environment detail and is not part of the
  project identity.

## Decision

- `Darwin-Finch` is the canonical name of the project and of the model. It is
  used in prose, the thesis, the model card and the README title.
- `darwin-ann` remains the distribution name and `darwin_ann` the importable
  module. They are technical identifiers, not the product name, and do not
  change in this ADR.
- `Darwin-ANN` and `Darwin-ANN/` are deprecated as prose names; they may appear
  only when quoting a historical path or an existing package name.
- `Darwin-s-Finch` is the local checkout directory; it is not a project name.
- `C0` and `C1` remain model variants of Darwin-Finch, as defined in
  `CONTEXT.md`.

## Consequences

- New documents use `Darwin-Finch`; existing documents are updated as they are
  touched.
- No import path or distribution name changes, so the change is documentation
  only and cannot break the lock or the tests.
- The thesis, README, STATUS and model card share one name and one definition
  of C0/C1.
