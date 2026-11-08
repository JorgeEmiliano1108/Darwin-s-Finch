# ARCHITECTURE.md — Darwin-ANN

## 1. Stack Tecnológico

### Versiones exactas (`requirements.lock`)

```text
torch==2.15.0
transformers==4.57.6
tokenizers==0.22.2
datasets==4.8.5
accelerate==1.15.0
peft==0.21.2
numpy==2.3.3
pandas==2.3.3
scipy==1.18.1
scikit-learn==1.9.1
PyYAML==6.0.3
einops==0.8.2
mlflow==3.17.2
huggingface-hub==0.36.2
pyarrow==25.0.1
pytest==9.2.0
ruff==0.17.3
uv==0.13.6
```

| Componente | Versión | Uso |
|---|---|---|
| Python | 3.12.x | Intérprete del entorno virtual |
| torch | 2.15.0 | Entrenamiento, gradientes y ataques |
| transformers | 4.57.6 | DNABERT-2 y código remoto |
| tokenizers | 0.22.2 | Tokenizer BPE de DNABERT-2 |
| datasets | 4.8.5 | Carga y cache de datos |
| accelerate | 1.15.0 | Dispositivo, mixed precision |
| peft | 0.21.2 | Adaptadores opcionales en recovery |
| genoarmory | vendorizado (GitHub `efa462d`) | Ataques PGD y utilidades de evaluación |
| numpy | 2.3.3 | Álgebra numérica |
| pandas | 2.3.3 | Contrato tabular CIRCLE-Seq |
| scikit-learn | 1.9.1 | ROC-AUC y métricas |
| scipy | 1.18.1 | Tests estadísticos |
| PyYAML | 6.0.3 | Configuración de experimentos |
| einops | 0.8.2 | Dependencia de DNABERT-2 |
| mlflow | 3.17.2 | Registro de runs y artefactos |
| huggingface-hub | 0.36.2 | Descarga de pesos con revisión fija |
| pyarrow | 25.0.1 | Parquet |
| pytest | 9.2.0 | Tests |
| ruff | 0.17.3 | Lint y formato |
| uv | 0.13.6 | Resolución y lock |

### Restricciones de resolución

La combinación anterior es la única que resuelve simultáneamente los pins de `transformers` y `datasets`:

```text
transformers 4.57.6 → huggingface-hub >=0.34,<1.0, tokenizers >=0.22.0,<=0.23.0
datasets 5.1.0     → huggingface-hub >=1.31,<3.0          (descartado)
datasets 4.8.5     → huggingface-hub >=0.25,<2.0, pyarrow>=21
mlflow 3.17.2      → pyarrow <26
intersección       → huggingface-hub 0.36.2, tokenizers 0.22.2, pyarrow 25.0.1
scipy 1.18.1       → numpy >=2.0,<2.8
```

`numpy==2.3.3` y `pandas==2.3.3` son la línea 2.x más reciente validada con `datasets 4.8.5`; `numpy 2.5.4` y `pandas 3.1.0` no tienen conflicto declarado, pero son posteriores al release de `datasets` y se evitan por precaución. `tokenizers 0.23.0` no existe como release final; por eso se fija `0.22.2`.

`genoarmory` no se instala desde PyPI: el wheel `0.1.0` no expone el módulo importable. Se vendoriza `GenoArmory.py` desde el commit `efa462d93fda6cd8b473dd830ac50d969831662d` en `src/darwin_ann/vendor/genoarmory/`; ver ADR 0005.

### Instalación en Fedora

```bash
sudo dnf install -y python3.12 python3.12-devel gcc gcc-c++ make git git-lfs
git lfs install

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel

# Wheel CUDA por defecto en Linux. Para CPU:
# pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install torch==2.15.0

pip install -r requirements.lock

python -m pip check
python -c "import torch, transformers, datasets, tokenizers; print('env OK')"
PYTHONPATH=src python -c "from darwin_ann.vendor.genoarmory import GenoArmory; print('GenoArmory OK')"

# Pesos DNABERT-2 con revisión inmutable
hf download zhihan1996/DNABERT-2-117M \
  --revision 7bce263b15377fc15361f52cfab88f8b586abda0 \
  --local-dir models/pretrained/DNABERT-2-117M
```

DNABERT-2 se carga con `trust_remote_code=True` y `revision` fija. La atención usa siempre la rama PyTorch portable en lugar del kernel Triton, para que CPU y GPU se comporten igual; no se instala `flash-attn`. El código remoto importa `einops`, que por eso es una dependencia de runtime.

---

## 2. Arquitectura de Módulos

Los cinco módulos son módulos profundos: una interfaz pequeña expone el comportamiento completo y es la superficie de test. Ningún script de `scripts/` implementa lógica de dominio; solo orquesta.

### 2.1 `Data`

**Responsabilidad:** cargar, validar y normalizar CIRCLE-Seq; construir splits guía-disjuntos; tokenizar y entregar `DataLoader` deterministas.

```python
def load_circle_seq(cfg: DataConfig) -> pd.DataFrame: ...

def validate_circle_seq(df: pd.DataFrame) -> pd.DataFrame: ...

def prepare_splits(df: pd.DataFrame, cfg: DataConfig) -> dict[str, pd.DataFrame]: ...

def load_splits(cfg: DataConfig) -> dict[str, pd.DataFrame]: ...

def build_dataloaders(
    splits: dict[str, pd.DataFrame],
    tokenizer: PreTrainedTokenizerBase,
    cfg: DataConfig,
) -> dict[str, DataLoader]: ...
```

**Contrato de `load_circle_seq`**

- Entrada: `cfg.raw_dir = data/raw/circle_seq/`, `cfg.file_glob`, `cfg.seed`.
- Acepta `.tsv`, `.csv` o `.parquet`; normaliza a `data/processed/circle_seq.parquet`.
- Esquema obligatorio:

| Columna | Tipo | Invariante |
|---|---|---|
| `record_id` | string | Único |
| `guide_id` | string | Agrupa los registros de una misma guía |
| `guide_seq` | string | 20 nt sin gaps, alfabeto `ACGT-` |
| `target_seq` | string | Longitud alineada con `guide_seq`; `-` representa un gap |
| `label` | int8 | `1` = sitio off-target activo; `0` = negativo |
| `chrom` | string | Cromosoma de referencia |
| `pos` | int64 | Coordenada 1-based |
| `strand` | string | `+` o `-` |
| `mismatches` | int16 | Mismatches guía-target, excluyendo gaps |
| `bulge_type` | string | `none`, `DNA` o `RNA` |
| `source_assay` | string | `CIRCLE-Seq` |

- Rechaza caracteres fuera de `ACGT-`, longitudes alineadas distintas, `guide_seq`
  sin exactamente 20 bases, `label` fuera de `{0,1}` y duplicados
  `(guide_seq, target_seq)`.
- Un gap en `target_seq` es un bulge DNA; un gap en `guide_seq` es un bulge RNA.
  `bulge_type` debe coincidir con el lado del gap (ADR-0006).
- Los negativos deben estar presentes en el crudo o generarse en `01_prepare_data.py` con semilla registrada; nunca se generan dentro del entrenamiento.

**Contrato de `prepare_splits` / `load_splits`**

- `prepare_splits` asigna guías completas y escribe `{train,val,test}.parquet` y
  `manifest.json` con `write_once`.
- Splits `train`, `val`, `test` con `guide_id` disjuntos; proporciones `80/10/10`
  por registro y por positivos, estratificadas por `label`.
- Tolerancia `±3 pp`, ampliada a `1.5 × mayor cuota de una guía` cuando la
  granularidad lo exige (ADR-0008).
- Cada split debe contener ambas clases; si no, `prepare_splits` falla.
- `load_splits` lee los Parquet y verifica los SHA-256 del manifiesto.

**Contrato de `build_dataloaders`**

- Tokenizer inyectado: `AutoTokenizer.from_pretrained(..., trust_remote_code=True)`
  o el adaptador mock de `tokenization.py`.
- `max_length=128`, `padding="max_length"`, `truncation=True`.
- Es puro: no calcula ni escribe splits ni artefactos.
- `DataLoader` con `shuffle=True` solo en `train`; `worker_init_fn` y `generator`
  derivados de `cfg.seed` mediante `reproducibility.py`.

### 2.2 `Model`

**Responsabilidad:** construir el clasificador DNABERT-2-117M y ejecutar el fine-tuning de C0 con early stopping.

```python
def build_c0(cfg: ModelConfig) -> nn.Module: ...

def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device = "auto",
) -> EvalResult: ...

def finetune_c0(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
    *,
    app_config: AppConfig | None = None,
    test_loader: DataLoader | None = None,
    data_info: dict | None = None,
) -> Path: ...
```

**Contrato de `build_c0`**

- `AutoModelForSequenceClassification.from_pretrained(cfg.model_id, num_labels=2, trust_remote_code=True, revision=cfg.revision)`.
- Cabeza de clasificación con dropout `0.1`; `ignore_mismatched_sizes=False`.
- Congela embeddings solo si `cfg.freeze_embeddings=True`; por defecto se fine-tunea el encoder completo.
- `cfg.use_mock=True` construye un clasificador local diminuto con la misma interfaz, sin descargar pesos; se usa en tests.

**Contrato de `evaluate`**

- Devuelve `EvalResult(loss, auc, accuracy, n_examples, positive_rate)`.
- Un split vacío o con una sola clase falla explícitamente; nunca se convierte
  un AUC indefinido en `0.0`.

**Contrato de `finetune_c0`**

- Optimizador `AdamW`, `lr=3e-5`, `weight_decay=0.01`, warmup `10%`, grad clipping `1.0`.
- `epochs=5`, early stopping con `patience=2` sobre `val_auc`; el tamaño de batch
  lo fija `data.batch_size` y se registra en la configuración resuelta.
- Mixed precision `bf16` si el dispositivo lo soporta; si no, `fp16` con `GradScaler`; en CPU, `fp32`.
- Pesos en `models/{modelo}/{exp_id}/`: `pytorch_model.bin`, `config.json` y,
  si se proporciona `TrainConfig.tokenizer_dir`, `tokenizer/`.
- Procedencia en `results/runs/{exp_id}/`: `run_manifest.json`, `metrics.json`,
  `resolved_config.yaml` y `training_history.json` (ADR-0009).
- El manifiesto registra `git_sha`, entorno, revisión HF, configuración resuelta,
  hashes de datos/splits y hash de los pesos.
- Los artefactos son write-once: un `exp_id` existente falla salvo
  `overwrite=True`, que borra ese run y sus pesos antes de reintentar.
- Devuelve la ruta del directorio de procedencia (`results/runs/{exp_id}`).

### 2.3 `Attack`

**Responsabilidad:** generar ejemplos adversariales sobre tokens discretos, cachearlos por procedencia y devolver predicciones tipadas. FGSM y PGD se implementan de forma nativa sobre el mismo seam de tokens; no se usa GenoArmory para PGD (ADR-0010).

```python
class TokenSpace(Protocol):
    identity: str
    candidate_ids: tuple[int, ...]
    pad_token_id: int
    def is_special(self, token_id: int) -> bool: ...
    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str: ...

@dataclass(frozen=True)
class AttackContext:
    model: nn.Module
    token_space: TokenSpace
    model_hash: str
    split_hash: str
    max_length: int
    exp_id: str
    source_exp_id: str
    model_id: str
    model_revision: str | None
    split_name: str = "test"
    device: str = "auto"
    results_dir: Path = Path("results/adversarial")

def run_fgsm_attack(loader, context, *, epsilon: float, seed: int) -> AttackResult: ...
def run_pgd_attack(loader, context, *, epsilon: float, iterations: int, seed: int) -> AttackResult: ...
def run_attack(loader, context, *, attack: str, epsilon: float, iterations: int, seed: int) -> AttackResult: ...
```

**Seam de tokens**

- `TokenSpace` tiene dos adaptadores: `ACGTTokenSpace` (mock) y `HFTokenSpace` (DNABERT-2).
- Solo se sustituyen ids de `candidate_ids` y solo en posiciones cuyo id actual también es candidato. En el mock son `A, C, G, T`: no se tocan gaps (`-`) ni tokens especiales.
- En DNABERT-2 solo son elegibles los tokens de una base; sustituir un token BPE multi-base cambiaría la longitud alineada y rompería el presupuesto L0.

**Contrato común**

- `epsilon` es presupuesto **L0**: fracción máxima de posiciones elegibles sustituidas. Valores aprobados: `{0.01, 0.05, 0.10}`.
- `k = max(1, floor(epsilon * L_eligible))` si `epsilon > 0`; `k = 0` si `epsilon = 0`. `L_eligible` cuenta posiciones con `attention_mask=1` y token candidato.
- `iterations` solo aplica a PGD; FGSM exige `iterations=1`.
- **Token FGSM untargeted**:
  1. `loss = CE(f(x), y)`; se captura el gradiente en la salida del embedding.
  2. Para cada posición elegible `i`, se puntúa cada candidato `v` como `s(i,v) = grad_i · (E[v] - E[x_i])`.
  3. Se eligen las `k` posiciones con mayor `max_v s(i,v)` y se escribe el mejor candidato **distinto** del actual.
  4. `[CLS]`, `[SEP]`, `[PAD]`, `[UNK]`, gaps y la `attention_mask` se preservan.
  5. No se usa `x + epsilon * sign(g)`; la proyección es discreta sobre embeddings.
- **Token PGD**: repite el paso desde la secuencia adversarial actual y proyecta de vuelta a la bola L0 alrededor de la secuencia limpia; tras cada iteración solo las `k` posiciones seleccionadas pueden diferir de la limpia. PGD con `iterations=1` coincide con FGSM.
- Los ataques se ejecutan **solo sobre `test`**; `AttackContext` rechaza cualquier otro split.
- ASR, Adv AUC y Delta AUC pertenecen a `Metrics`; `Attack` devuelve tensores limpios y adversariales, no métricas.

`AttackResult` contiene `clean_input_ids`, `adv_input_ids`, `attention_mask`, `clean_logits`, `adv_logits`, `clean_preds`, `adv_preds`, `labels`, `attack`, `epsilon`, `iterations`, `seed`, `runtime_s`, `cache_key` y `from_cache`.

**Caché**

- Artefacto write-once en `results/adversarial/{cache_key}.pt` con sidecar `{cache_key}.json`.
- `cache_key = sha256(schema_version, model_hash, model_id, model_revision, token_space.identity, max_length, split_name, split_hash, attack, epsilon, iterations, seed)`.
- `exp_id` no forma parte de la clave: el mismo modelo, split y ataque reutilizan un único artefacto entre experimentos.
- El sidecar registra el SHA-256 del `.pt`. Un artefacto huérfano o con hash distinto es un error, nunca una reconstrucción silenciosa.
- El payload no incluye tiempo de ejecución, de modo que un artefacto cacheado es idempotente y no colisiona al reejecutar.

### 2.4 `Plasticity`

**Responsabilidad:** transformar C0 en C1 mediante pruning estructural y diversidad sináptica, preservando la interfaz de clasificación.

```python
def apply_structural_pruning(
    model: nn.Module,
    sparsity: float,
    schedule: str,
) -> nn.Module: ...

def apply_synaptic_diversity(
    model: nn.Module,
    noise_std: float,
    mask_ratio: float,
    seed: int,
) -> nn.Module: ...
```

**Contrato de `apply_structural_pruning`**

- `sparsity=0.30`, `schedule="magnitude"` como configuración inicial.
- Pruning global por magnitud sobre pesos lineales de las capas 1–11 del encoder.
- Excluye embeddings, `LayerNorm`, bias y la cabeza de clasificación.
- Materializa máscaras binarias persistentes en `models/c1/{exp_id}/pruning_masks.pt`; el forward aplica `weight * mask`.
- `sparsity` debe estar en `[0, 0.9]`; el modelo resultante conserva la firma `forward(input_ids, attention_mask) -> logits`.

**Contrato de `apply_synaptic_diversity`**

- `noise_std=0.01`, `mask_ratio=0.1`, `seed` obligatoria.
- Actúa solo sobre sinapsis supervivientes (`mask == 1`): ruido gaussiano `N(0, noise_std)` y máscara aleatoria de diversidad con fracción `mask_ratio`.
- No altera biases, `LayerNorm` ni la cabeza de clasificación.
- La definición operativa exacta y su justificación se registran en `docs/adr/0001-synaptic-diversity.md`.
- Devuelve una copia del modelo; no muta C0 in-place.

### 2.5 `Metrics`

**Responsabilidad:** calcular métricas de robustez de forma nativa y pura. No
delega en GenoArmory: el código vendorizado no expone rutinas de ASR/AUC
utilizables (ADR-0012). No duplica lógica de ataque ni de carga de resultados.

```python
def compute_clean_auc(clean_logits: torch.Tensor, labels: torch.Tensor) -> float: ...

def compute_attack_metrics(
    clean_logits: torch.Tensor,
    adv_logits: torch.Tensor,
    labels: torch.Tensor,
) -> AttackMetrics: ...

def compute_trivial_baseline(
    labels: torch.Tensor,
    *,
    seed: int,
) -> dict: ...
```

**Contrato de `compute_clean_auc`**

- `roc_auc_score(labels, softmax(clean_logits)[:, 1])`.
- Entrada pura: no carga modelos ni toca `DataLoader`.

**Contrato de `compute_attack_metrics`**

- `clean_preds = argmax(clean_logits)`, `adv_preds = argmax(adv_logits)`.
- `ASR = |{i: clean_preds[i] == labels[i] and adv_preds[i] != labels[i]}| / |{i: clean_preds[i] == labels[i]}|`. El denominador se restringe a los aciertos limpios.
- `Adv AUC = roc_auc_score(labels, softmax(adv_logits)[:, 1])`.
- `Delta AUC = Clean AUC - Adv AUC`.
- Devuelve `AttackMetrics` con `clean_auc`, `adv_auc`, `asr`, `delta_auc`,
  `n_clean_correct` y `n_total`.
- Si no hay aciertos limpios, `n_clean_correct=0` y la fila de ataque se marca
  inválida; nunca se inventa un denominador alternativo.

**Incertidumbre**

- `bootstrap_attack_intervals()` devuelve intervalos percentiles al 95% para
  ASR y Delta AUC, con 1000 remuestreos y la semilla del run (ADR-0015).
- ASR se remuestrea solo sobre los aciertos limpios; sin aciertos limpios el
  intervalo es `None`.
- Delta AUC se remuestrea por pares y omite las réplicas con una sola clase;
  si ninguna es válida, el intervalo es `None`.
- El JSON guarda un único objeto `uncertainty`; las filas limpias e inválidas
  lo dejan en `null`. No altera `valid`, `sanity_passed` ni `status`.

**Sanity check trivial**

- `majority_auc = 0.5` por construcción: un predictor constante produce scores
  empatados y ROC-AUC 0.5.
- `random_auc`: ROC-AUC de un scorer aleatorio sembrado con `seed`.
- `majority_acc`: frecuencia de la clase mayoritaria.
- Devuelve `{"majority_auc": 0.5, "random_auc": float, "majority_acc": float, "n_total": int}`.
- `evaluate_quality_gate()` aplica el umbral documentado
  `threshold = max(0.55, random_auc + 0.05)`, publica
  `sanity_threshold`, `sanity_margin = clean_auc - threshold` y
  `sanity_passed = n_clean_correct > 0 and margin >= 0`.
- `sanity_passed` es diagnóstico; `valid` describe integridad de procedencia
  (hashes, estado del run, generador), no calidad del modelo. Un run con
  `sanity_passed=false` conserva sus números correctos y no se acepta como
  evidencia.

**Informe y tracking**

- `scripts/05_compute_metrics.py` lee el run manifest y el manifiesto de ataques
  de C0, valida pesos y generador, y escribe `results/metrics/{exp_id}.json`
  write-once. Un fallo de procedencia escribe `valid=false`, `Pendiente` y no
  publica ASR ni Delta AUC.
- `scripts/06_update_tracking.py` regenera solo el bloque entre
  `<!-- TRACKING:START -->` y `<!-- TRACKING:END -->`; `--check` falla si está
  desactualizado.

---

## 3. Estructura de Directorios

```text
Darwin-ANN/
├── ARCHITECTURE.md
├── README.md
├── pyproject.toml
├── requirements.lock
├── configs/
│   ├── base.yaml
│   ├── c0_dnabert2.yaml
│   ├── c0_mock.yaml
│   ├── c1_pruning.yaml
│   └── attacks/
│       ├── fgsm.yaml
│       └── pgd.yaml
├── data/
│   ├── raw/
│   │   └── circle_seq/
│   │       └── circle_seq.parquet
│   ├── processed/
│   │   └── circle_seq.parquet
│   └── splits/
│       ├── train.parquet
│       ├── val.parquet
│       ├── test.parquet
│       └── manifest.json
├── docs/
│   └── adr/
│       ├── 0005-genoarmory-vendoring.md
│       ├── 0006-bulge-representation.md
│       ├── 0007-single-config-resolution.md
│       ├── 0008-guide-disjoint-stratified-split.md
│       ├── 0009-run-artifact-layout.md
│       └── 0010-attack-interface-and-l0.md
├── models/
│   ├── pretrained/
│   │   └── DNABERT-2-117M/
│   ├── c0/
│   │   └── {exp_id}/
│   └── c1/
│       └── {exp_id}/
├── src/
│   └── darwin_ann/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── model.py
│       ├── attack.py
│       ├── plasticity.py
│       ├── metrics.py
│       ├── reproducibility.py
│       ├── artifacts.py
│       ├── runs.py
│       ├── tokenization.py
│       └── vendor/
│           └── genoarmory/
│               ├── GenoArmory.py
│               ├── LICENSE
│               └── README.md
├── scripts/
│   ├── 01_prepare_data.py
│   ├── 02_finetune_c0.py
│   ├── 03_build_c1.py
│   ├── 04_run_attacks.py
│   ├── 05_compute_metrics.py
│   └── 06_update_tracking.py
├── results/
│   ├── adversarial/
│   ├── metrics/
│   │   └── {exp_id}.json
│   ├── checkpoints/
│   └── runs/
│       └── {exp_id}/
│           ├── run_manifest.json
│           ├── metrics.json
│           ├── resolved_config.yaml
│           └── training_history.json
└── tests/
    ├── test_data.py
    ├── test_model.py
    ├── test_attack.py
    ├── test_plasticity.py
    └── test_metrics.py
```

Reglas de rutas:

- `data/raw/` es inmutable; `data/processed/` y `data/splits/` se regeneran desde el crudo.
- `models/pretrained/` solo contiene pesos con revisión fija.
- `results/` es write-once por `exp_id`; un run nunca sobrescribe otro.
- `docs/adr/` documenta decisiones difíciles de revertir, no cambios triviales.

---

## 4. Pipeline de Experimentación

1. **Cargar configuración y fijar semillas.** Leer `configs/base.yaml` + el YAML del experimento, resolver herencia y ejecutar `set_global_seed(cfg.seed)`.
2. **Ingesta CIRCLE-Seq.** `load_circle_seq()` valida el esquema de `data/raw/circle_seq/`, normaliza a `data/processed/circle_seq.parquet` y rechaza duplicados o secuencias inválidas.
3. **Splits guía-disjuntos.** Generar `train/val/test` con `guide_id` disjuntos, estratificación por `label` y manifiestos SHA-256 en `data/splits/`.
4. **Tokenización.** `load_splits()` lee los splits verificados y
   `build_dataloaders()` aplica el tokenizer BPE de DNABERT-2 con
   `max_length=128` y devuelve `DataLoader` deterministas.
5. **Fine-tuning C0.** `finetune_c0()` entrena el clasificador binario con early stopping sobre `val_auc` y guarda checkpoint, tokenizer y configuración resuelta.
6. **Evaluación limpia de C0 + sanity check.** `compute_clean_auc()` sobre `test` produce `clean_auc_c0`; `compute_trivial_baseline()` calcula `majority_auc`, `random_auc` y `majority_acc`. Gate diagnóstico: `clean_auc_c0 >= max(0.55, random_auc + 0.05)`. Si falla, se publica `sanity_passed=false` y el run no se acepta como evidencia; `valid` sigue describiendo solo integridad de procedencia (ADR-0012), así que las métricas correctas no se ocultan.
7. **Generación adversarial.** `run_fgsm_attack()` y `run_pgd_attack()` se ejecutan para cada par `(epsilon, iterations)` de la matriz; los artefactos se cachean por hash.
8. **Construcción de C1.** `apply_structural_pruning(sparsity=0.30, schedule="magnitude")` y después `apply_synaptic_diversity(noise_std=0.01, mask_ratio=0.1, seed=cfg.seed)`; recovery fine-tune opcional según `configs/c1_pruning.yaml`.
9. **Evaluación de C1.** Evaluar C1 limpio y sobre los mismos sets adversariales cacheados, con el mismo split `test`.
10. **Métricas y tracking.** `compute_attack_metrics()` calcula `ASR`, `Adv AUC` y `Delta AUC`; `05_compute_metrics.py` escribe `results/metrics/{exp_id}.json`; `06_update_tracking.py` regenera la tabla de la sección 5.

Invariantes del pipeline:

- C0 y C1 se evalúan siempre sobre el mismo `test` y los mismos artefactos adversariales.
- Ningún paso reutiliza predicciones de otro `exp_id`.
- Si un paso falla, no se escribe un JSON parcial; el estado del experimento permanece `Pendiente` o `En curso`.
- Un run que no supera el gate trivial no puede pasar a `Completado` ni publicar métricas de robustez.

---

## 5. Matriz de Seguimiento (Tracking)

La tabla se autogenera con `scripts/06_update_tracking.py` a partir de `results/metrics/*.json`. El script escribe únicamente entre los marcadores `<!-- TRACKING:START -->` y `<!-- TRACKING:END -->`; el resto del documento no se toca. Con `--check`, falla si la tabla está desactualizada.

<!-- TRACKING:START -->
| ID Experimento | Modelo (C0/C1) | Ataque (None/FGSM/PGD) | Epsilon | Iteraciones | Clean AUC | ASR | Delta AUC | Estado (Pendiente/En curso/Completado) |
|---|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — | Pendiente |
<!-- TRACKING:END -->

Contrato de `results/metrics/{exp_id}.json`:

```json
{
  "exp_id": "EXP-EXAMPLE",
  "model": "C0",
  "attack": "None",
  "epsilon": 0.0,
  "iterations": 0,
  "clean_auc": 0.912,
  "asr": 0.0,
  "delta_auc": 0.0,
  "baseline": {
    "majority_auc": 0.5,
    "random_auc": 0.487,
    "majority_acc": 0.62
  },
  "sanity_margin": 0.362,
  "sanity_threshold": 0.55,
  "sanity_passed": true,
  "uncertainty": {
    "method": "percentile_bootstrap",
    "resamples": 1000,
    "confidence": 0.95,
    "asr": [0.18, 0.34],
    "delta_auc": [0.21, 0.48]
  },
  "valid": true,
  "status": "Completado",
  "run_manifest": "results/runs/EXP-EXAMPLE/run_manifest.json"
}
```

`06_update_tracking.py` valida las claves, ordena por `exp_id` y escribe valores con 3 decimales. Estados permitidos: `Pendiente`, `En curso`, `Completado`. Un JSON con `"valid": false` se escribe como `Pendiente` y no publica ASR ni Delta AUC.

---

## 6. Reglas de Reproducibilidad

1. **Semilla única y determinismo efectivo.** La semilla se declara solo en YAML (`seed`). `set_global_seed()` fija `PYTHONHASHSEED=0`, `random`, `numpy`, `torch`, `torch.cuda`, `worker_init_fn`, `generator` de `DataLoader`, y activa `torch.use_deterministic_algorithms(True)` con `CUBLAS_WORKSPACE_CONFIG=:4096:8`. No se permiten semillas por script ni aleatoriedad no sembrada. La misma semilla alimenta el scorer aleatorio de `compute_trivial_baseline`.

2. **Configuración y versiones inmutables por run.** Cada ejecución guarda en `results/runs/{exp_id}/run_manifest.json`: YAML resuelto, SHA del commit, contenido de `requirements.lock`, revisión HF de DNABERT-2 y versión de GenoArmory. Los overrides por CLI están prohibidos; cualquier cambio exige un YAML nuevo y un `exp_id` nuevo.

3. **Procedencia y caché verificables.** Se calcula SHA-256 de datos crudos, splits, checkpoints y máscaras de pruning. Los artefactos adversariales se cachean por `(model_hash, split_hash, attack, epsilon, iterations, seed)` y son write-once. Un resultado solo es válido si su `run_manifest.json` referencia hashes existentes; en caso contrario, el experimento vuelve a `Pendiente`.
