# One test lane on the real checkpoint

## Status

Accepted (2026-12-21). Supersedes ADR-0013.

## Context

The fast suite used a local mock DNABERT-2 (`_MockDNABERT`) and a character
tokenizer, while the real checkpoint ran only in a manual `slow` lane. The mock
kept the suite fast but hid defects on the real path: DNABERT-2's remote code
returns plain tuples and a tensor `hidden_states`, its module tree has no
`encoder`/`embedding` attributes, and pruning masks real encoder linears. All
three surfaced only when the tests started using the real checkpoint. A double
of the model under test also contradicts the project rule that no biological
evidence may come from a mock: the tests should exercise what production runs.

## Decision

- The test suite always builds the pinned DNABERT-2 checkpoint and its
  tokenizer from the local HuggingFace cache. Only the data stays synthetic
  (small ACGT DataFrames and the deterministic synthetic generator).
- `ModelConfig` always requires a 40-character revision.
  `use_mock`, `mock_vocab_size` and `mock_hidden_size` are removed, as are
  `_MockDNABERT`, `CharTokenizer` and `ACGTTokenSpace`.
- `TokenSpace` has a single adapter, `HFTokenSpace`; `token_space_for` always
  returns it.
- The tokenizer and model configuration are session fixtures. Each test builds
  a fresh model from the cache (about 0.2 s) instead of sharing mutable
  weights, and `real_model` seeds torch so the newly initialized classifier
  head is reproducible.
- The suite is CPU-only by contract: `conftest.py` clears
  `CUDA_VISIBLE_DEVICES` unless the caller sets it, matching the GPU-less CI
  runner and keeping timings comparable.
- `configs/*_synthetic.yaml` keep the pipeline runnable without real data.
- CI runs the whole suite on every push with a HuggingFace cache and a
  60-minute timeout. The `slow` marker and the separate slow workflow are
  removed.

## Consequences

- Every push exercises the production checkpoint; real-path regressions fail
  in CI instead of a manual lane.
- The suite grew from about 4 minutes to roughly 10-15 minutes on a 16-core
  CPU and is longer on CI runners; the first cold run needs network once.
- C1 suites peak around 5 GB of RSS. Pytest temporary directories hold
  hundreds of MB of checkpoints per test, so they should live on a real disk
  (`TMPDIR`), not a small tmpfs.
- ADR-0013's two-lane policy no longer applies. Its dependency-pinning
  decisions (uv lock, hashed export, dated audit) remain in force.
