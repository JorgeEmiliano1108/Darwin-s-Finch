# Seguridad — Darwin-Finch

Este documento describe el modelo de amenazas del pipeline y las mitigaciones
que ya están implementadas. No sustituye a una auditoría externa.

## Versiones soportadas

| Versión | Soporte |
|---|---|
| `main` | Sí |
| Versiones anteriores | No |

## Modelo de amenazas

El proyecto procesa tres clases de entrada no confiable:

1. **Pesos y código remoto de Hugging Face** (`trust_remote_code=True`).
2. **Artefactos locales** en `models/`, `results/` y `data/` que pueden ser
   modificados entre ejecuciones.
3. **Dependencias transitivas** instaladas desde PyPI.

La GPU y los datos de CIRCLE-Seq se consideran parte de un entorno de
investigación confiable; el objetivo es detectar corrupción accidental o
manipulación de artefactos, no aislar código malicioso con sandboxing.

## Modelo real de DNABERT-2

- `use_mock=False` exige una revisión de 40 caracteres hexadecimales
  (`ModelConfig` lo valida). No se aceptan ramas, etiquetas flotantes ni
  `revision=None`.
- La revisión fijada actual es
  `7bce263b15377fc15361f52cfab88f8b586abda0`; `configs/c0_dnabert2.yaml` y la
  suite `slow` la usan.
- `trust_remote_code=True` es necesario para DNABERT-2. La mitigación es fijar
  la revisión y tratar el código remoto como parte auditada del proyecto.
- La atención usa siempre la rama PyTorch portable, nunca el kernel Triton
  específico de CUDA.
- El pipeline no usa `Trainer`, no carga LightGlue, no ejecuta generación
  personalizada y no llama a `save_pretrained` con nombres de plantilla de chat
  no confiables.

## Artefactos y procedencia

- Los JSON se escriben de forma atómica y write-once; los artefactos existentes
  no se sobrescriben sin `--force`.
- `run_manifest.json` declara pesos, semilla, configuración y hashes de split.
- `src/darwin_ann/provenance.py` es el único punto de verificación. `load_c1`
  exige `plasticity.json`, comprueba los hashes de ambas máscaras, que la
  diversidad sea subconjunto del pruning y que la fuente C0 coincida con el
  manifiesto cuando se le pasa el hash esperado.
- El reporte de métricas cruza `source_exp_id`, `model_hash` y `split_hash` del
  manifiesto de ataques contra el run evaluado. Cualquier discrepancia produce
  `valid=false`, ASR/Delta `null` y ningún JSON parcial.
- Un checkpoint C1 corrupto o sin sidecar falla cerrado con `ProvenanceError`;
  nunca se cargan pesos sin verificar antes la procedencia.

## Dependencias

- `pyproject.toml` declara versiones exactas; `uv.lock` es la resolución
  autoritativa y `requirements.lock` es un export con hashes para `pip`.
- `scripts/14_audit_deps.py` ejecuta `uv audit --frozen` y lo contrasta con
  `security/audit-allowlist.json`: un aviso nuevo, de otro paquete o con la
  revisión vencida **falla CI**. Aceptar un riesgo exige una entrada con
  motivo y fecha de revisión.
- Estado del 2026-12-19: `filelock` se actualizó de 4.2.9 a 4.7.0 y se
  regeneró `requirements.lock`; la auditoría pasó de 41 a **11 avisos**, todos
  de `transformers` 4.x (documentados abajo). La lane `slow` de DNABERT-2 se
  re-ejecutó después del cambio y pasó.
- Dependabot propone actualizaciones semanales de Python/uv y de GitHub
  Actions.

### Riesgo aceptado: `transformers` 4.x

`transformers==4.57.6` acumula avisos conocidos cuyas versiones corregidas
están en la rama 5.x (por ejemplo `PYSEC-2026-2288`, `-2289`, `-2290`,
`-3929`, `-4174` y `PYSEC-2025-217`). Actualizar a 5.x es un cambio mayor que
puede romper el código remoto de DNABERT-2; se acepta el riesgo mientras el
pipeline no use las rutas afectadas (`Trainer`, LightGlue, generación
personalizada, `save_pretrained` con plantillas no confiables) y la lane `slow`
siga verde. La actualización se hará en una slice dedicada con evidencia del
modelo real.

`fsspec` se mantiene porque `huggingface-hub` lo requiere; se fijó en
`2026.9.0`, que no tiene avisos conocidos en el lock actual.

## GitHub Actions

Los workflows declaran `permissions: contents: read` y
`persist-credentials: false`. Las acciones se referencian por SHA de commit con
un comentario de versión (`actions/checkout`, `astral-sh/setup-uv`,
`actions/cache`), de modo que una etiqueta móvil no cambia el código ejecutado
sin revisión. Dependabot mantiene los pins al día. La allowlist de
auditoría está versionada y vence: una vulnerabilidad nueva se evalúa y, si
aplica, se corrige en una slice propia.

## Reportar una vulnerabilidad

Abre un aviso privado en el repositorio o contacta al mantenedor antes de
publicar detalles. Incluye la versión afectada, los pasos de reproducción y el
impacto esperado.
