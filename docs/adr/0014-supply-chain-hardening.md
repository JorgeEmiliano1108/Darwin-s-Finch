# Supply-chain hardening

## Status

Accepted (Phase 5 hardening).

## Context

The pipeline downloads DNABERT-2 with `trust_remote_code=True`, reloads local
checkpoints and installs a deep transitive dependency tree. Phase 5 already
produced a reproducible lock and fast/slow CI lanes (ADR-0013), but three gaps
remained:

- A direct `datasets` dependency was unused by the native pipeline and pulled
  in 16 transitive packages, including a vulnerable `fsspec`.
- A production model could be configured with `revision=None` or a floating
  branch, so the weights actually evaluated were not reproducible.
- CI had default write-capable permissions, persisted the checkout token, and
  had no dependency audit or automated update path.

Resolving immutable commit SHAs for GitHub Actions was impossible in the
development environment: `github.com` and `api.github.com` were unreachable,
while `raw.githubusercontent.com` worked.

## Decision

- Remove `datasets` from direct dependencies. The vendored GenoArmory adapter
  only mentions a `datasets` field in its own data schema; it does not import
  the package.
- Upgrade `fsspec` to `2026.9.0`, the newest release without known advisories
  in the current lock. It stays because `huggingface-hub` requires it.
- `ModelConfig` rejects `use_mock=False` unless `revision` is a 40-character
  lowercase hexadecimal commit SHA. The check lives in `__post_init__`, so
  every construction path (YAML, scripts, tests) is covered by one rule.
- Add `SECURITY.md` with the threat model for remote code, local artifacts and
  dependencies, including the accepted `transformers` 4.x risk.
- Add weekly Dependabot updates for `uv` and GitHub Actions.
- CI declares `permissions: contents: read`, checks out with
  `persist-credentials: false`, and runs `uv audit --frozen` as a report-only
  step (`continue-on-error: true`). A new advisory must be triaged, but it does
  not block an unrelated fix.
- Keep Actions referenced by major tag (`@v4`, `@v6`) for now. SHA pinning is
  a documented residual risk because the exact commit SHAs could not be
  resolved without network access to GitHub. Do not guess them.

## Consequences

- The native pipeline installs 70 packages instead of 86 and no longer carries
  the `datasets`/`fsspec` vulnerabilities that were fixed before the lock was
  regenerated.
- A non-mock run cannot silently use `main`; changing the model revision is an
  explicit config change.
- Dependency drift has an owner (Dependabot) and a visible, non-blocking audit
  signal.
- The remaining known advisories are confined to `transformers` 4.x. They are
  accepted while the slow lane proves DNABERT-2 still loads; moving to 5.x
  requires its own slice and real-model evidence.
- GitHub Actions tag references remain a supply-chain residual risk until a
  networked environment can resolve and pin the commit SHAs.
