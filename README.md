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
| 1 | C0: `Data` + `Model` + configuración + runs | Completada |
| 2 | `Attack` (FGSM/PGD) | Completada |
| 3 | `Plasticity` (C1) | Pendiente |
| 4 | `Metrics` + tracking | Pendiente |

> El pipeline mock de C0 y los ataques FGSM/PGD corren de extremo a extremo sin
> GPU ni descargas. Las fases 3–4 todavía no están implementadas.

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

## Uso rápido (mock, sin GPU ni descargas)

Genera un dataset sintético con mismatches y bulges, escribe los splits, entrena
un C0 diminuto y ejecuta la matriz de ataques:

```bash
python scripts/01_prepare_data.py --config configs/c0_mock.yaml
python scripts/02_finetune_c0.py --config configs/c0_mock.yaml
python scripts/04_run_attacks.py --config configs/attacks/fgsm.yaml
python scripts/04_run_attacks.py --config configs/attacks/pgd.yaml
```

Para repetir un `exp_id` existente, añade `--force` al segundo comando. Los
ataques son write-once: la segunda ejecución reutiliza la caché y reporta
`from_cache: true`. Los artefactos quedan así:

```text
data/raw/circle_seq_mock/synthetic_circle_seq.parquet
data/processed/circle_seq_mock.parquet
data/splits_mock/{train,val,test}.parquet
data/splits_mock/manifest.json
models/c0/EXP-MOCK-001/pytorch_model.bin
results/runs/EXP-MOCK-001/run_manifest.json
results/runs/EXP-MOCK-001/metrics.json
results/adversarial/{cache_key}.pt
results/adversarial/{cache_key}.json
```

## Uso con DNABERT-2

```bash
# Pesos con revisión inmutable
hf download zhihan1996/DNABERT-2-117M \
  --revision 7bce263b15377fc15361f52cfab88f8b586abda0 \
  --local-dir models/pretrained/DNABERT-2-117M

# Datos reales en data/raw/circle_seq/ (csv, tsv o parquet)
python scripts/01_prepare_data.py --config configs/c0_dnabert2.yaml
python scripts/02_finetune_c0.py --config configs/c0_dnabert2.yaml
```

Este camino descarga pesos y tokenizer; no está cubierto por la suite rápida.

DNABERT-2 se carga con `trust_remote_code=True` y `revision` fija. Si el host no
tiene `flash-attn`, se usa `attn_implementation="eager"`.

## Estructura

```text
configs/            Configuración por experimento (herencia con defaults:)
docs/
  STATUS.md         Estado real del proyecto y decisiones
  CONTEXT.md        Glosario de dominio
  adr/              Decisiones difíciles de revertir
scripts/            Orquestación fina (01 datos, 02 fine-tuning C0, 04 ataques)
src/darwin_ann/
  config.py         Carga y resolución de configuración
  data.py           Ingesta, validación, splits y DataLoaders
  model.py          Construcción, evaluación, carga y fine-tuning de C0
  attack.py         FGSM/PGD nativo, TokenSpace y caché adversarial
  reproducibility.py Semillas y determinismo
  artifacts.py      Escritura atómica write-once y hashes
  runs.py           RunManifest y layout results/runs/{exp_id}
  tokenization.py   Tokenizer real, adaptador mock y TokenSpace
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
