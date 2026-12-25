# Darwin-Finch

Robustez adversarial para la predicción de sitios **off-target** de CRISPR-Cas9
con **DNABERT-2**. La distribución se publica como `darwin-ann` y el módulo se
importa como `darwin_ann`; ver ADR-0016.

El proyecto compara dos modelos:

- **C0**: clasificador DNABERT-2-117M afinado sobre CIRCLE-Seq.
- **C1**: C0 con *pruning* estructural y diversidad sináptica, evaluado sobre
  los mismos ejemplos adversariales que C0.

Sobre ambos se ejecutan ataques **FGSM** y **PGD** con presupuesto L0 y se
reportan `Clean AUC`, `ASR` y `Delta AUC`.

## Estado

Fases 0–5 completadas. La suite de pruebas usa siempre el checkpoint real fijado de DNABERT-2 (solo los datos son sintéticos) y el CI ejecuta la suite completa en cada push (ADR-0025). El estado detallado, con lo que falta y por qué, vive en [`docs/STATUS.md`](docs/STATUS.md); `ARCHITECTURE.md` es la especificación objetivo y `docs/STATUS.md` la fuente de verdad de lo implementado.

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

## Uso rápido (datos sintéticos, modelo real)

Requiere el checkpoint de DNABERT-2 en la caché local de HuggingFace (la suite
lo descarga una vez si hay red). Los datos son sintéticos y deterministas.

```bash
uv run python scripts/01_prepare_data.py --config configs/c0_synthetic.yaml
uv run python scripts/01_prepare_data.py --config configs/c0_dnabert2.yaml --check
uv run python scripts/02_finetune_c0.py --config configs/c0_synthetic.yaml
uv run python scripts/03_build_c1.py --config configs/c1_synthetic.yaml
uv run python scripts/04_run_attacks.py --config configs/attacks/fgsm.yaml
uv run python scripts/05_compute_metrics.py \
  --run results/runs/EXP-SYNTHETIC-001/run_manifest.json \
  --attacks results/adversarial/attack_runs/EXP-SYNTHETIC-FGSM.json
uv run python scripts/05_compute_metrics.py \
  --run results/runs/EXP-C1-SYNTHETIC/run_manifest.json \
  --attacks results/adversarial/attack_runs/EXP-SYNTHETIC-FGSM.json
uv run python scripts/06_update_tracking.py
uv run python scripts/06_update_tracking.py --check
```

Para repetir un `exp_id` existente, añade `--force` al script 02 o 03. Los
ataques son write-once: la segunda ejecución reutiliza la caché y reporta
`from_cache: true`. Los artefactos quedan así:

```text
data/splits_synthetic/{train,val,test}.parquet
models/c0/EXP-SYNTHETIC-001/pytorch_model.bin
models/c1/EXP-C1-SYNTHETIC/{pytorch_model.bin,pruning_masks.pt,diversity_masks.pt,plasticity.json}
results/runs/{exp_id}/run_manifest.json
results/runs/{exp_id}/metrics.json
results/adversarial/{cache_key}.pt
results/adversarial/attack_runs/EXP-SYNTHETIC-FGSM.json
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

Este camino descarga pesos y tokenizer si no están en caché. La suite de
pruebas usa el mismo checkpoint fijado con datos sintéticos (ADR-0025).

DNABERT-2 se carga con `trust_remote_code=True` y `revision` fija. La atención
usa siempre la rama PyTorch portable (no el kernel Triton), para que CPU y GPU
produzcan el mismo comportamiento; `einops` es necesario porque el código remoto
lo importa al cargar. `ModelConfig` rechaza cualquier revisión que no sea un
commit SHA de 40 caracteres hexadecimales.

## Ingesta de CIRCLE-seq real (GSE228569)

Hay dos fuentes públicas verificadas de datos **CRISPR CIRCLE-seq** (no confundir
con *Circle-seq* de eccDNA, que mide otro fenómeno):

- Tsai et al. (2017), `10.1038/nmeth.4278` (PMC5924695): tabla suplementaria 2
  (adaptador `CircleSeqSupplementarySource`) y lecturas crudas en SRA
  `SRP103697` / BioProject `PRJNA382385`, reproducibles con
  [`tsailabSJ/circleseq`](https://github.com/tsailabSJ/circleseq).
- GEO [`GSE228569`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE228569)
  (Mayuranathan et al., 2023, PMID 37400614): exportación real del pipeline de
  Tsai en `GSE228569_RAW.tar`, fichero
  `GSM7124235_CIRCLEseq_175_identified_matched.txt.gz`.

Para normalizar esa exportación al contrato canónico `REQUIRED_COLUMNS` y
registrar su procedencia (SHA-256 de entrada y salida, recuentos y tipos de
*bulge*):

```bash
uv run python scripts/15_ingest_circle_seq.py \
  --input data/raw/circle_seq_gse228569/GSM7124235_CIRCLEseq_175_identified_matched.txt.gz \
  --output data/processed/circle_seq_gse228569.parquet \
  --manifest data/processed/circle_seq_gse228569_manifest.json \
  --source-name GSE228569 \
  --source-url "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE228569"
```

El adaptador `CircleSeqPipelineSource` recorta el PAM de 2 nt, conserva los
*bulges* de ADN/ARN de las columnas alineadas, recalcula `mismatches` y colapsa
pares duplicados `(guide_seq, target_seq)` de forma determinista. En GSE228569
obtiene **670 pares únicos de 683 filas** (1 guía, solo positivos:
`DNA=146`, `RNA=60`, `none=464`), con `split_ready: false`: **valida la ingesta
real, no la generalización del modelo**. El dataset primario para entrenar y
evaluar sigue siendo el benchmark multi-guía NAR 2020 descrito en
[`docs/DATASET.md`](docs/DATASET.md) y la decisión está registrada en
[ADR-0028](docs/adr/0028-circleseq-pipeline-adapter.md).

## Estructura

El árbol completo, con cada módulo de `src/darwin_ann/`, vive en
[`ARCHITECTURE.md`](ARCHITECTURE.md) §3. De un vistazo:

```text
configs/       Configuración por experimento (herencia con defaults:)
docs/          STATUS, CONTEXT, DATASET, ADR, gobernanza
scripts/       Orquestación fina (01 datos → 13 reportes)
src/darwin_ann/  Paquete instalable darwin_ann
tests/         Suite de contrato por módulo
uv.lock        Resolución reproducible con hashes
```

## Calidad

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

La suite usa siempre el checkpoint fijado de DNABERT-2 (desde la caché local) y
datos sintéticos; no hay lane separada ni marcador `slow` (ADR-0025). CI ejecuta
lint, formato y la suite completa con el lock congelado y caché de HuggingFace.

## Documentación

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — especificación del sistema.
- [`docs/STATUS.md`](docs/STATUS.md) — qué está hecho, qué no y por qué.
- [`PLAN.md`](PLAN.md) — estrategia y hoja de ruta por rebanadas.
- [`TASK.md`](TASK.md) — backlog ejecutable con criterios de aceptación.
- [`docs/CONTEXT.md`](docs/CONTEXT.md) — vocabulario de dominio.
- [`docs/DATASET.md`](docs/DATASET.md) — dataset card y protocolo de partición.
- [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) — model card generada desde el manifiesto.
- [`docs/DPIA.md`](docs/DPIA.md) y [`docs/CLASSIFICATION_MEMO.md`](docs/CLASSIFICATION_MEMO.md) — privacidad y gap assessment regulatorio.
- [`docs/adr/`](docs/adr/) — decisiones arquitectónicas.
- [`SECURITY.md`](SECURITY.md) — modelo de amenazas y riesgos aceptados.
