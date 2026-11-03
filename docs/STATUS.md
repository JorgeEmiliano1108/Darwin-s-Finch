# STATUS — Darwin-ANN

> Fuente de verdad sobre lo implementado. `ARCHITECTURE.md` describe el sistema
> objetivo; este documento describe el sistema real.
>
> Última actualización: 2026-11-02.
>
> **Aviso:** la Fase 0 (higiene, Git, documentación y gates) está cerrada. La
> Fase 1 **no está implementada todavía**; los módulos y comandos que aparecen
> como "Planificado" no existen aún.

## Fases

| Fase | Alcance | Estado | Criterio de salida |
|---|---|---|---|
| 0 | Higiene, Git, docs, gates | **Completada** | Historial de commits, ruff limpio, pytest verde, estado honesto |
| 1 | C0: Data + Model + config + runs | **Pendiente** | `c0_mock` corre de extremo a extremo y produce manifiesto verificable |
| 2 | Attack (FGSM/PGD) | Pendiente | Ataques cacheados por procedencia sobre C0 |
| 3 | Plasticity (C1) | Pendiente | C1 con máscaras persistentes y diversidad sináptica |
| 4 | Metrics + tracking | Pendiente | ASR/Delta AUC y tabla autogenerada |
| 5 | Integración y CI | Pendiente | Pipeline completo + CI + smoke real |

## Módulos

| Módulo | Fichero | Estado |
|---|---|---|
| Configuración | `src/darwin_ann/config.py` | **Planificado** (Fase 1) |
| Reproducibilidad | `src/darwin_ann/reproducibility.py` | **Planificado** (Fase 1) |
| Artefactos | `src/darwin_ann/artifacts.py` | **Planificado** (Fase 1) |
| Runs | `src/darwin_ann/runs.py` | **Planificado** (Fase 1) |
| Tokenización | `src/darwin_ann/tokenization.py` | **Planificado** (Fase 1) |
| `Data` | `src/darwin_ann/data.py` | Implementado con contrato antiguo; refactor de Fase 1 pendiente |
| `Model` | `src/darwin_ann/model.py` | Implementado con contrato antiguo; refactor de Fase 1 pendiente |
| `Attack` | — | **No existe** |
| `Plasticity` | — | **No existe** |
| `Metrics` | — | **No existe** (solo un `metrics.json` mínimo en Fase 1) |
| Orquestación | `scripts/01`, `scripts/02` | **Planificado** (Fase 1) |

## Decisiones tomadas (2026-11-01)

| ID | Decisión | Registro |
|---|---|---|
| D1 | Split 80/10/10 por registros, guías disjuntas, estratificado por `label`, tolerancia ±3 pp (ampliada por granularidad cuando hay pocas guías) | ADR-0008 |
| D2 | Bulges representados con `-` en secuencias alineadas | ADR-0006 |
| D3 | `prepare_splits()` escribe; `build_dataloaders()` es puro | ADR-0008 |
| D4 | `results/runs/{exp_id}` para manifiestos; `models/` solo para pesos | ADR-0009 |
| D5 | Tokenizer inyectado en `build_dataloaders`; el espacio ACGT se encapsula en `tokenization.py` | Pendiente de ADR en Fase 2 |
| D6 | Lock: se mantiene `requirements.lock`; migración a `uv.lock` en Fase 5 | Pendiente |
| D7 | `skills-main/` fuera del repo (ignorado en `.gitignore`) | `.gitignore` |

## Contratos objetivo de la Fase 1 (ninguno verificado todavía)

Estos contratos están decididos y documentados, pero **el código actual aún no
los cumple**. Se verificarán al cerrar la Fase 1.

- Una sola semilla declarada en YAML (`seed` de nivel superior).
- `defaults:` se resuelve de forma recursiva y se detectan ciclos.
- Las claves desconocidas se rechazan por sección.
- `pos >= 1`; `mismatches` se calcula vectorizado y excluye gaps.
- `build_dataloaders` no escribe artefactos.
- Los splits y el `processed` se escriben con `write_once` (idempotente si el
  contenido es idéntico; error si cambia).
- El manifiesto registra `git_sha` real, revisión HF, hash del lock, hashes de
  splits/datos, semilla y configuración resuelta.
- Un split de validación con una sola clase falla explícitamente.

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

Disponible hoy:

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Disponible al cerrar la Fase 1:

```bash
python scripts/01_prepare_data.py --config configs/c0_mock.yaml
python scripts/02_finetune_c0.py --config configs/c0_mock.yaml
```
