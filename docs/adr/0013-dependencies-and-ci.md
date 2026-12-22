# Reproducible dependencies and CI lanes

## Status

Accepted (Phase 5). Superseded by ADR-0025 (the two-lane policy is retired;
the dependency-pinning decisions remain in force).

## Context

The project had a hand-maintained `requirements.lock` listing only direct
dependencies, with no transitive pins and no hashes. `pyproject.toml` declared
no runtime dependencies. There was no CI, so a regression could land without
anyone noticing. The fast suite must never download DNABERT-2.

## Decision

- `pyproject.toml` is the source of truth for direct runtime and dev
  dependencies, all pinned to exact versions.
- `uv.lock` is the authoritative resolution and contains transitive packages
  with hashes.
- `requirements.lock` is a generated, hashed export for environments that use
  plain `pip`:
  `uv export --format requirements-txt --no-emit-project --all-groups`.
  It is never edited by hand.
- Dead dependencies (`mlflow`, `accelerate`, `peft`, `scipy`, `datasets`) are
  removed from direct requirements. MLflow can be revisited as an optional
  mirror after the JSON metrics schema is frozen.
- `einops` stays as a **runtime** dependency: DNABERT-2's remote modeling code
  imports it at load time even though this repository never calls it directly.
  The slow DNABERT-2 lane caught this after an earlier removal.
- `matplotlib` stays in the **dev** group only, because the vendored
  GenoArmory source imports it at module load. The runtime package does not
  depend on it.
- CI (`.github/workflows/ci.yml`) runs `ruff check`,
  `ruff format --check` and `pytest -m "not slow"` against the frozen lock.
- The real-model smoke test lives in `tests/test_slow_dnabert2.py`, is marked
  `slow`, and runs only from the manual `Slow DNABERT-2` workflow.
- `pyproject.toml` sets `addopts = "-ra -m 'not slow'"`; `pytest -m slow`
  overrides it explicitly.

## Update procedure

```bash
uv lock
uv export --format requirements-txt --no-emit-project --all-groups \
  --output-file requirements.lock
uv sync --frozen --all-groups
uv run pytest -m "not slow"
```

Any dependency change requires a new lock commit and a green fast CI run. The
slow lane is evidence, not a gate for every push.

## Consequences

- A clean machine can reproduce the exact environment from hashes.
- CI fails on drift between `pyproject.toml` and `uv.lock`.
- The fast suite stays fast and network-free; the real model is still covered
  by an explicit manual lane.
