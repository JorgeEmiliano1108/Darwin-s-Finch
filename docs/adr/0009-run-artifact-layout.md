# Run artifacts live under results/runs/{exp_id}

## Context

`finetune_c0` wrote everything, including the manifest, under
`models/c0/{run_id}/`. `ARCHITECTURE.md` specifies
`results/runs/{exp_id}/run_manifest.json`, and `run_id` had no relationship with
the `exp_id` used by metrics and tracking. A default `run_id="c0"` plus
`overwrite=False` made the second run fail.

## Decision

- `results/runs/{exp_id}/` is the run directory. It contains
  `run_manifest.json`, `resolved_config.yaml` and `metrics.json`.
- `models/{model}/{exp_id}/` contains only weights and tokenizer:
  `pytorch_model.bin`, `config.json`, `tokenizer/`.
- `exp_id` replaces `run_id` as the single run identifier.
- Writes are write-once. Re-running the same `exp_id` raises
  `FileExistsError` unless `--force` is passed; `--force` removes that run's
  directory and weights before retrying.
- `RunManifest` records at minimum: schema version, `exp_id`, git SHA, Python and
  torch versions, requirements lock hash, model id and HF revision, seed, resolved
  config, data/split hashes, weights hash, training summary and status.
- A manifest is written only after training succeeds. A failed run leaves no
  partial JSON.

## Consequences

- Metrics and tracking can locate a run by `exp_id` without guessing.
- Weights can be garbage-collected independently of provenance.
- `git_sha` is meaningful because the repository has commits; a dirty tree is
  recorded as such.
