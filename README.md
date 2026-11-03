# Darwin-ANN

Robustez adversarial para la predicción de sitios **off-target** de CRISPR-Cas9
con **DNABERT-2**.

El proyecto compara dos modelos:

- **C0**: clasificador DNABERT-2-117M afinado sobre CIRCLE-Seq.
- **C1**: C0 con *pruning* estructural y diversidad sináptica (fase posterior).

Sobre ambos se ejecutan ataques **FGSM** y **PGD** con presupuesto L0 y se
reportan `Clean AUC`, `ASR` y `Delta AUC`.

## Estado

| Fase | Alcance | Estado |
|---|---|---|
| 0 | Higiene, Git, documentación, gates de calidad | Completada |
| 1 | C0: `Data` + `Model` + configuración + runs | **Pendiente** |
| 2 | `Attack` (FGSM/PGD) | Pendiente |
| 3 | `Plasticity` (C1) | Pendiente |
| 4 | `Metrics` + tracking | Pendiente |

> **Aviso:** la Fase 1 todavía no está implementada. Los comandos de "Uso
> rápido" y las rutas marcadas como planificadas aún no existen.

El detalle vive en [`docs/STATUS.md`](docs/STATUS.md). `ARCHITECTURE.md` es la
especificación objetivo; `docs/STATUS.md` es la fuente de verdad sobre lo que
está implementado.

## Requisitos

- Linux (probado en Fedora)
- Python 3.12.x (el proyecto no soporta 3.13/3.14)
- `uv` o `venv` + `pip`

## Instalación

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel
pip install -r requirements.lock
python -m pip check
```

## Uso rápido (mock, sin GPU ni descargas) — planificado para Fase 1

Cuando la Fase 1 esté cerrada, estos comandos generarán un dataset sintético,
escribirán los splits y entrenarán un C0 diminuto:

```bash
# Aún no disponible: scripts/ no existe hasta cerrar la Fase 1
python scripts/01_prepare_data.py --config configs/c0_mock.yaml
python scripts/02_finetune_c0.py --config configs/c0_mock.yaml
```

Artefactos esperados al cerrar la Fase 1:

```text
data/raw/circle_seq_mock/synthetic_circle_seq.parquet
data/processed/circle_seq_mock.parquet
data/splits_mock/{train,val,test}.parquet
data/splits_mock/manifest.json
models/c0/EXP-MOCK-001/pytorch_model.bin
results/runs/EXP-MOCK-001/run_manifest.json
results/runs/EXP-MOCK-001/metrics.json
```

## Uso con DNABERT-2 — planificado para Fase 1

```bash
# Pesos con revisión inmutable
hf download zhihan1996/DNABERT-2-117M \
  --revision 7bce263b15377fc15361f52cfab88f8b586abda0 \
  --local-dir models/pretrained/DNABERT-2-117M

# Datos reales en data/raw/circle_seq/ (csv, tsv o parquet)
# Aún no disponible: scripts/ no existe hasta cerrar la Fase 1
python scripts/01_prepare_data.py --config configs/c0_dnabert2.yaml
python scripts/02_finetune_c0.py --config configs/c0_dnabert2.yaml
```

DNABERT-2 se carga con `trust_remote_code=True` y `revision` fija. Si el host no
tiene `flash-attn`, se usa `attn_implementation="eager"`.

## Estructura

```text
configs/            Configuración por experimento (herencia con defaults:)
docs/
  STATUS.md         Estado real del proyecto y decisiones
  CONTEXT.md        Glosario de dominio
  adr/              Decisiones difíciles de revertir
scripts/            Orquestación fina (planificado, Fase 1)
src/darwin_ann/
  config.py         Carga y resolución de configuración (planificado)
  data.py           Ingesta, validación, splits y DataLoaders
  model.py          Construcción y fine-tuning de C0
  reproducibility.py Semillas y determinismo (planificado)
  artifacts.py      Escritura atómica write-once y hashes (planificado)
  runs.py           RunManifest y layout results/runs/{exp_id} (planificado)
  tokenization.py   Tokenizer real y adaptador mock (planificado)
  vendor/           GenoArmory vendorizado (MIT)
tests/              Suite de contrato por módulo
```

## Calidad

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

La suite por defecto es rápida y no descarga modelos. Los tests de integración
con DNABERT-2 se marcan con `@pytest.mark.slow`.

## Documentación

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — especificación del sistema.
- [`docs/STATUS.md`](docs/STATUS.md) — qué está hecho, qué no y por qué.
- [`docs/CONTEXT.md`](docs/CONTEXT.md) — vocabulario de dominio.
- [`docs/adr/`](docs/adr/) — decisiones arquitectónicas.
