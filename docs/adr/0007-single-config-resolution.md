# One configuration module with resolved defaults

## Context

Each dataclass (`DataConfig`, `ModelConfig`, `TrainConfig`) implemented its own
`from_yaml`, rejected unknown keys, and ignored the `defaults: [base]` key used
by the experiment YAMLs. As a result:

- `configs/c1_pruning.yaml` could not be loaded by any class.
- `configs/c0_mock.yaml` could not run end to end because no `data` section was
  resolved from `base.yaml`.
- `seed` and `batch_size` appeared in both `data` and `training`, so two values
  could silently diverge.

## Decision

A single module, `darwin_ann.config`, owns all configuration types and the only
public loading interface:

```python
def load_config(path: str | Path) -> AppConfig: ...
```

- `defaults:` is resolved recursively, relative to the config file's directory,
  with cycle detection. Child keys override parent keys (deep merge).
- `AppConfig` has `data`, `model`, `training`, `plasticity` and `attack`
  sections, plus `exp_id` and `seed`.
- `seed` and `exp_id` are declared **only at the top level** of the YAML.
  Section-level `seed` keys are rejected. `load_config` injects the single seed
  into `DataConfig` and `TrainConfig` for operational use.
- Unknown keys are rejected per section.
- `batch_size` lives only in `data`; `training.batch_size` was removed.
- The per-dataclass `from_yaml` methods were removed. `data.py` and `model.py`
  import their config types from `config.py`.

## Consequences

- Adding a new experiment is a new YAML, not new parsing code.
- A typo in nested configuration fails loudly.
- `config.py` is a leaf module (stdlib only) and can be tested without torch.
- The resolved configuration is recorded in the run manifest.
