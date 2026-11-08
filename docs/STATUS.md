# STATUS — Darwin-ANN

> Fuente de verdad sobre lo implementado. `ARCHITECTURE.md` describe el sistema
> objetivo; este documento describe el sistema real.
>
> Última actualización: 2026-11-08.
>
> **Aviso:** las Fases 0–5 están cerradas. El pipeline mock corre de extremo a
> extremo con los scripts 01→06, la suite rápida es determinista y sin red, y
> el modelo real DNABERT-2 se cubre con una lane `slow` manual.

## Fases

| Fase | Alcance | Estado | Criterio de salida |
|---|---|---|---|
| 0 | Higiene, Git, docs, gates | **Completada** | Historial de commits, ruff limpio, pytest verde, estado honesto |
| 1 | C0: Data + Model + config + runs | **Completada** | `c0_mock` corre de extremo a extremo y produce manifiesto verificable |
| 2 | Attack (FGSM/PGD) | **Completada** | Ataques cacheados por procedencia sobre C0 |
| 3 | Plasticity (C1) | **Completada** | C1 con máscaras persistentes, diversidad y evaluación sobre ataques C0 |
| 4 | Metrics + tracking | **Completada** | ASR/Delta AUC nativos y tabla autogenerada con `--check` |
| 5 | Integración y CI | **Completada** | Lock con hashes, CI rápido y smoke real `slow` |

## Módulos

| Módulo | Fichero | Estado |
|---|---|---|
| Configuración | `src/darwin_ann/config.py` | Implementado: `AppConfig`, `load_config`, herencia `defaults:`, `PlasticityConfig` |
| Reproducibilidad | `src/darwin_ann/reproducibility.py` | Implementado: `set_global_seed`, `seeded_generator`, `seed_worker` |
| Artefactos | `src/darwin_ann/artifacts.py` | Implementado: `write_once` atómico + hashes |
| Runs | `src/darwin_ann/runs.py` | Implementado: `RunManifest` en `results/runs/{exp_id}` |
| Tokenización | `src/darwin_ann/tokenization.py` | Implementado: tokenizer real + adaptador mock |
| `Data` | `src/darwin_ann/data.py` | Implementado: ingesta, validación con gaps, `prepare_splits`, `load_splits`, `build_dataloaders` |
| `Device` | `src/darwin_ann/device.py` | Implementado: resolución de dispositivo y movimiento de batches |
| `Model` | `src/darwin_ann/model.py` | Implementado: `build_c0`, `load_c0`, `evaluate`, `predict_logits`; `finetune_c0` delega |
| `Training` | `src/darwin_ann/training.py` | Implementado: bucle de entrenamiento, checkpoint y artefactos del run |
| `Attack` | `src/darwin_ann/attack.py` | Implementado: `AttackContext`, FGSM, PGD, caché y manifiesto de ataques |
| `Plasticity` | `src/darwin_ann/plasticity.py` | Implementado: pruning global, `MaskedLinear`, diversidad y máscaras |
| `C1` | `src/darwin_ann/c1.py` | Implementado: `build_c1_experiment`, `load_c1`, sidecars de procedencia |
| `Provenance` | `src/darwin_ann/provenance.py` | Implementado: verificación fail-closed de runs, ataques y checkpoints C1 |
| `Adversarial eval` | `src/darwin_ann/adversarial_eval.py` | Implementado: C1 evalúa los artefactos C0 sin reatacar |
| `Metrics` | `src/darwin_ann/metrics.py` | Implementado: AUC, ASR, Delta AUC, baseline trivial e intervalos bootstrap |
| `Metrics report` | `src/darwin_ann/metrics_report.py` | Implementado: validación de hashes/generador y registros `results/metrics` |
| `Tracking` | `src/darwin_ann/tracking.py` | Implementado: tabla entre marcadores y `--check` |
| Orquestación | `scripts/01`–`scripts/06` | Implementado para C0, C1, ataques, métricas y tracking |

## Decisiones tomadas (2026-11-01)

| ID | Decisión | Registro |
|---|---|---|
| D1 | Split 80/10/10 por registros, guías disjuntas, estratificado por `label`, tolerancia ±3 pp (ampliada por granularidad cuando hay pocas guías) | ADR-0008 |
| D2 | Bulges representados con `-` en secuencias alineadas | ADR-0006 |
| D3 | `prepare_splits()` escribe; `build_dataloaders()` es puro | ADR-0008 |
| D4 | `results/runs/{exp_id}` para manifiestos; `models/` solo para pesos | ADR-0009 |
| D5 | Tokenizer inyectado en `build_dataloaders`; el espacio ACGT se encapsula en `tokenization.py` | ADR-0010 |
| D6 | Lock: `uv.lock` es la resolución autoritativa; `requirements.lock` es un export con hashes | ADR-0013 |
| D7 | `skills-main/` fuera del repo (ignorado en `.gitignore`) | `.gitignore` |
| D8 | FGSM/PGD nativos sobre `TokenSpace`; no se usa GenoArmory para PGD | ADR-0010 |
| D9 | C1 carga C0, poda capas 1–11, persiste máscaras y distribución determinista | ADR-0001/0003/0004 |
| D10 | La caché adversarial pertenece al generador C0; C1 consume `adv_input_ids` | ADR-0011 |
| D11 | Métricas nativas puras; JSON es la fuente de verdad; MLflow fuera del camino crítico | ADR-0012 |
| D12 | Cadena de suministro: `revision` fijada obligatoria, lock con hashes, auditoría informativa y Dependabot | ADR-0014 |
| D13 | ASR y Delta AUC publican intervalos bootstrap deterministas; no alteran la validez de procedencia | ADR-0015 |

## Contratos verificados en Fase 1

- Una sola semilla declarada en YAML (`seed` de nivel superior).
- `defaults:` se resuelve de forma recursiva y se detectan ciclos.
- Las claves desconocidas se rechazan por sección.
- `pos >= 1`; `mismatches` se calcula vectorizado y excluye gaps.
- `guide_seq` tiene 20 bases sin gaps; los gaps de `target_seq` son DNA y los
  de `guide_seq` son RNA (ADR-0006).
- `prepare_splits` asigna guías completas, estratifica por `label` y comprueba
  la tolerancia ampliada por granularidad (ADR-0008).
- `build_dataloaders` no escribe artefactos.
- Los splits y el `processed` se escriben con `write_once` (idempotente si el
  contenido es idéntico; error si cambia).
- El manifiesto registra `git_sha` real, revisión HF, hash del lock, hashes de
  splits/datos, semilla y configuración resuelta.
- Un split de evaluación con una sola clase falla explícitamente.
- Los pesos viven en `models/` y la procedencia en `results/runs/{exp_id}`
  (ADR-0009).

## Contratos verificados en Fase 2

- `TokenSpace` expone `identity`, `candidate_ids`, `pad_token_id`,
  `is_special` y `decode`; `ACGTTokenSpace` y `HFTokenSpace` lo implementan
  (ADR-0010).
- Solo se sustituyen posiciones con `attention_mask=1` y token candidato; los
  especiales y los gaps nunca cambian.
- `epsilon` es L0: `k = max(1, floor(epsilon * L_eligible))`, o `0` si
  `epsilon=0`.
- FGSM es un paso; PGD itera y proyecta a la bola L0. PGD con una iteración
  coincide con FGSM.
- Los ataques se ejecutan solo sobre `test`; `AttackContext` rechaza otros
  splits.
- La caché es write-once, atómica y con sidecar de hash. Un `.pt` huérfano o
  alterado falla explícitamente.
- `cache_key` cubre modelo, split, token space, `max_length`, ataque, epsilon,
  iteraciones y semilla; `exp_id` queda fuera para permitir reutilización.
- Los payloads cacheados excluyen `runtime_s`, de modo que reejecutar una clave
  existente no provoca colisión.
- `scripts/04` escribe `results/adversarial/attack_runs/{exp_id}.json` con el
  generador y la matriz de ataques; C1 se evalúa sobre esos mismos ejemplos.

## Contratos verificados en Fase 3

- La poda es global por magnitud y ceroa exactamente `floor(sparsity * N)`
  pesos elegibles; las máscaras son booleanas y persistentes.
- Solo se podan las capas 1–11 del encoder; embeddings, LayerNorm, bias y
  cabeza quedan intactos. C0 nunca se muta.
- `MaskedLinear` aplica `weight * mask` en el forward; recovery no puede
  despodar.
- La diversidad usa un `torch.Generator` local sembrado: mismo seed, mismas
  máscaras y pesos; la máscara efectiva es `pruning ∩ diversity`.
- `models/c1/{exp_id}` contiene pesos, `pruning_masks.pt`,
  `diversity_masks.pt` y `plasticity.json`; `load_c1` reconstruye las máscaras
  antes de cargar el state dict.
- `load_c1` falla cerrado: exige `plasticity.json`, verifica los hashes de
  ambas máscaras, comprueba que diversidad sea subconjunto de pruning y que la
  fuente C0 coincida con el manifiesto cuando se le pasa el hash esperado.
- El manifiesto del run incluye `source_exp_id`, `recovery_epochs` y el hash
  del directorio de pesos.

## Contratos verificados en Fase 4

- `compute_attack_metrics` restringe ASR a los aciertos limpios y publica
  `n_clean_correct`, `n_total`, `Adv AUC` y `Delta AUC`.
- El baseline trivial es determinista por seed y se registra como diagnóstico
  (`sanity_passed`). El umbral es `max(0.55, random_auc + 0.05)` y el margen se
  publica como `sanity_margin`; un run por debajo conserva métricas correctas y
  no altera `valid` ni `status`.
- Un fallo de procedencia (pesos cambiados, generador, fuente o split distinto,
  run no exitoso, sidecar C1 inválido) produce `valid=false`, `Pendiente`,
  ASR/Delta `null` y ningún JSON parcial.
- El reporte cruza `source_exp_id` y `split_hash` del manifiesto de ataques
  contra el run evaluado; un ataque de otro experimento o split no publica
  métricas.
- C0 y C1 escriben registros en `results/metrics/{exp_id}.json`; los IDs de
  ataque incluyen el experimento del modelo para no colisionar.
- ASR y Delta AUC incluyen un objeto `uncertainty` con intervalos percentiles
  al 95% (1000 remuestreos, semilla del run). Las filas limpias e inválidas lo
  dejan en `null`; la incertidumbre no cambia `valid` ni `status`.
- `scripts/06` solo toca el bloque entre marcadores y `--check` falla si la
  tabla está desactualizada.

## Contratos verificados en Fase 5

- `pyproject.toml` declara las dependencias directas con versión exacta;
  `uv.lock` resuelve transitivas y `requirements.lock` se exporta con hashes.
- `tests/test_packaging.py` falla si el lock pierde hashes o vuelve una
  dependencia muerta.
- CI ejecuta `ruff check`, `ruff format --check` y `pytest -m "not slow"` con
  `uv sync --frozen`.
- El test real de DNABERT-2 está marcado `slow`, entrena un batch, ejecuta
  FGSM/PGD, construye C1, recarga y calcula métricas. No entra en la suite
  rápida.
- `pytest -m slow` se ejecutó en CPU el 2026-11-08: 1 test pasado (58 s),
  incluyendo descarga/carga del checkpoint fijado, FGSM/PGD, C1 y métricas.
- El modelo real necesita `einops` (lo importa su código remoto) y usa siempre
  la rama de atención PyTorch, no el kernel Triton.
- `load_c0` reconstruye la arquitectura desde el `model_id` fijado y carga el
  `pytorch_model.bin` local; el checkpoint propio no contiene el código remoto.
- `pytest` por defecto excluye `slow`; `pytest -m slow` lo activa.
- `use_mock=False` exige una revisión de 40 caracteres hexadecimales; ramas y
  etiquetas flotantes se rechazan en `ModelConfig`.
- `datasets` se eliminó del conjunto directo: no lo usa el pipeline nativo y
  arrastraba 16 transitivas. `fsspec` permanece por `huggingface-hub` y se fijó
  en `2026.9.0`.
- CI declara `permissions: contents: read`, no persiste credenciales y ejecuta
  `uv audit --frozen` en modo informativo; Dependabot cubre `uv` y Actions.
- `SECURITY.md` documenta el modelo de amenazas y el riesgo aceptado de
  `transformers` 4.x mientras la lane `slow` siga verde.

## Deuda pendiente (heredada del análisis)

| ID | Tema | Fase |
|---|---|---|
| DT-16 | `model.py` concentraba entrenamiento y evaluación | Resuelto en Fase 3.0 (`training.py`, `device.py`) |
| DT-18 | `requirements.lock` no es un lock con transitivas/hashes | Resuelto en Fase 5 (`uv.lock` + export con hashes) |
| DT-19 | Faltan tests `@slow` con DNABERT-2 real | Resuelto en Fase 5 (`tests/test_slow_dnabert2.py`) |
| DT-21 | Interfaz de Attack infraespecificada (tokenizer, cache key) | Resuelto en ADR-0010 |
| DT-22 | ADRs de pruning, diversidad y recovery | Resuelto en ADR-0001/0003/0004 |
| DT-23 | Convención de idioma: código/ADR en inglés, docs de usuario en español | Resuelto en `CONTEXT.md` |
| DT-24 | `mlflow` está en el lock pero no se usa | Resuelto en Fase 5 (dependencia eliminada) |
| DT-25 | CI no existe; el lock no se valida en cada push | Resuelto en Fase 5 (`.github/workflows/ci.yml`) |

## Verificación

```bash
uv sync --frozen --all-groups
uv run pytest -m "not slow"
uv run ruff check .
uv run ruff format --check .
uv run pytest -m slow        # lane manual: DNABERT-2 real
```

Pipeline mock de extremo a extremo (sin red):

```bash
uv run python scripts/01_prepare_data.py --config configs/c0_mock.yaml
uv run python scripts/02_finetune_c0.py --config configs/c0_mock.yaml
uv run python scripts/03_build_c1.py --config configs/c1_mock.yaml
uv run python scripts/04_run_attacks.py --config configs/attacks/fgsm.yaml
uv run python scripts/05_compute_metrics.py \
  --run results/runs/EXP-MOCK-001/run_manifest.json \
  --attacks results/adversarial/attack_runs/EXP-MOCK-FGSM.json
uv run python scripts/05_compute_metrics.py \
  --run results/runs/EXP-C1-MOCK/run_manifest.json \
  --attacks results/adversarial/attack_runs/EXP-MOCK-FGSM.json
uv run python scripts/06_update_tracking.py --check
```

`tests/test_end_to_end.py` ejecuta los scripts en un directorio temporal y
comprueba que los artefactos, hashes, manifiestos y la caché adversarial son
reales. La segunda ejecución del script 04 debe reportar `from_cache: true`.
