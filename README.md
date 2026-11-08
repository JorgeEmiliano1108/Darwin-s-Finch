# Darwin-ANN

Robustez adversarial para la predicción de sitios **off-target** de CRISPR-Cas9
con **DNABERT-2**.

El proyecto compara dos modelos:

- **C0**: clasificador DNABERT-2-117M afinado sobre CIRCLE-Seq.
- **C1**: C0 con *pruning* estructural y diversidad sináptica, evaluado sobre
  los mismos ejemplos adversariales que C0.

Sobre ambos se ejecutan ataques **FGSM** y **PGD** con presupuesto L0 y se
reportan `Clean AUC`, `ASR` y `Delta AUC`.

## Estado

| Fase | Alcance | Estado |
|---|---|---|
| 0 | Higiene, Git, documentación, gates de calidad | Completada |
| 1 | C0: `Data` + `Model` + configuración + runs | Completada |
| 2 | `Attack` (FGSM/PGD) | Completada |
| 3 | `Plasticity` (C1) | Completada |
| 4 | `Metrics` + tracking | Completada |
| 5 | Integración, lock con hashes y CI | Completada |

> El pipeline mock corre de extremo a extremo sin GPU ni descargas: datos, C0,
> C1, ataques FGSM/PGD, métricas nativas y tabla de tracking. El modelo real se
> cubre con una lane `slow` manual.

El detalle vive en [`docs/STATUS.md`](docs/STATUS.md). `ARCHITECTURE.md` es la
especificación objetivo; `docs/STATUS.md` es la fuente de verdad sobre lo que
está implementado.

## Requisitos

- Linux (probado en Fedora)
- Python 3.12.x (el proyecto no soporta 3.13/3.14)
- `uv` (recomendado) o `venv` + `pip`

## Instalación

```bash
uv sync --frozen --all-groups
```

Alternativa con `pip` y hashes:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements.lock
python -m pip check
```

## Uso rápido (mock, sin GPU ni descargas)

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
uv run python scripts/06_update_tracking.py
uv run python scripts/06_update_tracking.py --check
```

Para repetir un `exp_id` existente, añade `--force` al script 02 o 03. Los
ataques son write-once: la segunda ejecución reutiliza la caché y reporta
`from_cache: true`. Los artefactos quedan así:

```text
data/splits_mock/{train,val,test}.parquet
models/c0/EXP-MOCK-001/pytorch_model.bin
models/c1/EXP-C1-MOCK/{pytorch_model.bin,pruning_masks.pt,diversity_masks.pt,plasticity.json}
results/runs/{exp_id}/run_manifest.json
results/runs/{exp_id}/metrics.json
results/adversarial/{cache_key}.pt
results/adversarial/attack_runs/EXP-MOCK-FGSM.json
results/metrics/{exp_id}.json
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

DNABERT-2 se carga con `trust_remote_code=True` y `revision` fija. La atención
usa siempre la rama PyTorch portable (no el kernel Triton), para que CPU y GPU
produzcan el mismo comportamiento; `einops` es necesario porque el código remoto
lo importa al cargar. `use_mock=False` rechaza cualquier revisión que no sea un
commit SHA de 40 caracteres hexadecimales.

## Estructura

```text
configs/            Configuración por experimento (herencia con defaults:)
docs/
  STATUS.md         Estado real del proyecto y decisiones
  CONTEXT.md        Glosario de dominio
  adr/              Decisiones difíciles de revertir
scripts/            Orquestación fina (01 datos → 06 tracking)
src/darwin_ann/
  config.py         Carga y resolución de configuración
  data.py           Ingesta, validación, splits y DataLoaders
  device.py         Resolución de dispositivo y batches
  model.py          Construcción, evaluación, carga y fine-tuning de C0
  training.py       Bucle de entrenamiento y artefactos del run
  attack.py         FGSM/PGD nativo, TokenSpace y caché adversarial
  plasticity.py     Pruning estructural, máscaras y diversidad sináptica
  c1.py             Construcción, persistencia y carga de C1
  provenance.py     Verificación fail-closed de runs, ataques y checkpoints C1
  adversarial_eval.py Evaluación de C1 sobre artefactos adversariales C0
  metrics.py        AUC, ASR, Delta AUC y baseline trivial
  metrics_report.py Informe validado en results/metrics
  tracking.py       Tabla autogenerada entre marcadores
  reproducibility.py Semillas y determinismo
  artifacts.py      Escritura atómica write-once y hashes
  runs.py           RunManifest y layout results/runs/{exp_id}
  tokenization.py   Tokenizer real, adaptador mock y TokenSpace
  vendor/           GenoArmory vendorizado (MIT, sin uso en el camino nativo)
tests/              Suite de contrato por módulo
uv.lock             Resolución reproducible con hashes
```

## Calidad

```bash
uv run pytest -m "not slow"
uv run ruff check .
uv run ruff format --check .
uv run pytest -m slow        # lane real DNABERT-2, manual
```

La suite por defecto es rápida y no descarga modelos. Los tests de integración
con DNABERT-2 se marcan con `@pytest.mark.slow`. CI ejecuta lint, formato y la
suite rápida con el lock congelado; el modelo real corre en el workflow manual
`Slow DNABERT-2`.

## Documentación

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — especificación del sistema.
- [`docs/STATUS.md`](docs/STATUS.md) — qué está hecho, qué no y por qué.
- [`docs/CONTEXT.md`](docs/CONTEXT.md) — vocabulario de dominio.
- [`docs/adr/`](docs/adr/) — decisiones arquitectónicas.
- [`SECURITY.md`](SECURITY.md) — modelo de amenazas y riesgos aceptados.
