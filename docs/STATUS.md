# STATUS — Darwin-ANN

> Fuente de verdad sobre lo implementado. `ARCHITECTURE.md` describe el sistema
> objetivo; este documento describe el sistema real.
>
> Última actualización: 2026-11-02.
>
> **Aviso:** la Fase 0 (higiene, Git, documentación y gates) y la Fase 1
> (C0: Data + Model + configuración + runs) están cerradas. El pipeline mock
> corre de extremo a extremo y está cubierto por `tests/test_end_to_end.py`.

## Fases

| Fase | Alcance | Estado | Criterio de salida |
|---|---|---|---|
| 0 | Higiene, Git, docs, gates | **Completada** | Historial de commits, ruff limpio, pytest verde, estado honesto |
| 1 | C0: Data + Model + config + runs | **Completada** | `c0_mock` corre de extremo a extremo y produce manifiesto verificable |
| 2 | Attack (FGSM/PGD) | Pendiente | Ataques cacheados por procedencia sobre C0 |
| 3 | Plasticity (C1) | Pendiente | C1 con máscaras persistentes y diversidad sináptica |
| 4 | Metrics + tracking | Pendiente | ASR/Delta AUC y tabla autogenerada |
| 5 | Integración y CI | Pendiente | Pipeline completo + CI + smoke real |

## Módulos

| Módulo | Fichero | Estado |
|---|---|---|
| Configuración | `src/darwin_ann/config.py` | Implementado: `AppConfig`, `load_config`, herencia `defaults:` |
| Reproducibilidad | `src/darwin_ann/reproducibility.py` | Implementado: `set_global_seed`, `seeded_generator`, `seed_worker` |
| Artefactos | `src/darwin_ann/artifacts.py` | Implementado: `write_once` atómico + hashes |
| Runs | `src/darwin_ann/runs.py` | Implementado: `RunManifest` en `results/runs/{exp_id}` |
| Tokenización | `src/darwin_ann/tokenization.py` | Implementado: tokenizer real + adaptador mock |
| `Data` | `src/darwin_ann/data.py` | Implementado: ingesta, validación con gaps, `prepare_splits`, `load_splits`, `build_dataloaders` |
| `Model` | `src/darwin_ann/model.py` | Implementado: `build_c0`, `evaluate`, `finetune_c0` |
| `Attack` | — | **No existe** |
| `Plasticity` | — | **No existe** |
| `Metrics` | — | **No existe** (solo un `metrics.json` mínimo en Fase 1) |
| Orquestación | `scripts/01`, `scripts/02` | Implementado para C0 |

## Decisiones tomadas (2026-11-01)

| ID | Decisión | Registro |
|---|---|---|
| D1 | Split 80/10/10 por registros, guías disjuntas, estratificado por `label`, tolerancia ±3 pp (ampliada por granularidad cuando hay pocas guías) | ADR-0008 |
| D2 | Bulges representados con `-` en secuencias alineadas | ADR-0006 |
| D3 | `prepare_splits()` escribe; `build_dataloaders()` es puro | ADR-0008 |
| D4 | `results/runs/{exp_id}` para manifiestos; `models/` solo para pesos | ADR-0009 |
| D5 | Tokenizer inyectado en `build_dataloaders`; el espacio ACGT se encapsula en `tokenization.py` | Implementado; ADR formal en Fase 2 |
| D6 | Lock: se mantiene `requirements.lock`; migración a `uv.lock` en Fase 5 | Pendiente |
| D7 | `skills-main/` fuera del repo (ignorado en `.gitignore`) | `.gitignore` |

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

## Deuda pendiente (heredada del análisis)

| ID | Tema | Fase |
|---|---|---|
| DT-16 | `model.py` sigue concentrando entrenamiento y evaluación; extraer más si crece | 2 |
| DT-18 | `requirements.lock` no es un lock con transitivas/hashes | 5 |
| DT-19 | Faltan tests `@slow` con DNABERT-2 real | 5 |
| DT-21 | Interfaz de Attack infraespecificada (tokenizer, cache key) | 2 |
| DT-22 | ADRs 0001–0004 (pruning, epsilon, diversidad) aún no escritos | 3 |
| DT-23 | Convención de idioma: código/ADR en inglés, docs de usuario en español | Resuelto en `CONTEXT.md` |

## Verificación

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python scripts/01_prepare_data.py --config configs/c0_mock.yaml
python scripts/02_finetune_c0.py --config configs/c0_mock.yaml
```

`tests/test_end_to_end.py` ejecuta los dos scripts en un directorio temporal y
comprueba que los artefactos, hashes y el manifiesto son reales.
