# ARCHITECTURE.md — Darwin-Finch

## 1. Stack Tecnológico

### Versiones exactas (dependencias directas)

```text
torch==2.15.0
transformers==4.57.6
tokenizers==0.22.2
huggingface-hub==0.36.2
numpy==2.3.3
pandas==2.3.3
pyarrow==25.0.1
scikit-learn==1.9.1
einops==0.8.2
PyYAML==6.0.3
pytest==9.2.0
ruff==0.17.3
uv==0.13.6
```

`uv.lock` contiene la resolución completa (transitivas incluidas) y
`requirements.lock` es el export con hashes para `pip`.

| Componente | Versión | Uso |
|---|---|---|
| Python | 3.12.x | Intérprete del entorno virtual |
| torch | 2.15.0 | Entrenamiento, gradientes y ataques |
| transformers | 4.57.6 | DNABERT-2 y código remoto |
| tokenizers | 0.22.2 | Tokenizer BPE de DNABERT-2 |
| genoarmory | vendorizado (GitHub `efa462d`) | Fuente vendorizada; el camino nativo no lo usa |
| numpy | 2.3.3 | Álgebra numérica |
| pandas | 2.3.3 | Contrato tabular CIRCLE-Seq |
| scikit-learn | 1.9.1 | ROC-AUC y métricas |
| PyYAML | 6.0.3 | Configuración de experimentos |
| einops | 0.8.2 | Dependencia de DNABERT-2 |
| huggingface-hub | 0.36.2 | Descarga de pesos con revisión fija |
| pyarrow | 25.0.1 | Parquet |
| pytest | 9.2.0 | Tests |
| ruff | 0.17.3 | Lint y formato |
| uv | 0.13.6 | Resolución y lock |

### Restricciones de resolución

`transformers 4.57.6` exige `huggingface-hub >=0.34,<1.0` y
`tokenizers >=0.22.0,<=0.23.0`; de ahí los pins `huggingface-hub 0.36.2` y
`tokenizers 0.22.2`. `datasets`, `accelerate`, `peft`, `scipy` y `mlflow` no
forman parte del conjunto directo: si una extensión futura los necesita, se
añaden con su propio ADR y lock. `numpy==2.3.3` y `pandas==2.3.3` son la línea
2.x validada con el resto del conjunto.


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

Los cinco módulos de dominio (Data, Model, Attack, Plasticity y Metrics) son módulos profundos: una interfaz pequeña expone el comportamiento completo y es la superficie de test. `evaluation.py` es un módulo puro compartido por Model y Training. Ningún script de `scripts/` implementa lógica de dominio; solo orquesta.

### 2.1 `Data`

**Responsabilidad:** cargar, validar y normalizar CIRCLE-Seq; construir splits guía-disjuntos; tokenizar y entregar `DataLoader` deterministas.

```python
def load_circle_seq(cfg: DataConfig) -> pd.DataFrame: ...

def validate_circle_seq(df: pd.DataFrame) -> pd.DataFrame: ...

def prepare_splits(
    df: pd.DataFrame,
    cfg: DataConfig,
    *,
    negatives: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]: ...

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
- Los negativos deben estar presentes en el crudo o derivarse con la política de `sources.py` (`build_labeled_dataset`) que `01_prepare_data.py` aplica **por partición** tras asignar guías, con semilla registrada; nunca se generan dentro del entrenamiento ni antes de partir (ADR-0020, ADR-0021).

**Contrato de `prepare_splits` / `load_splits`**

- `prepare_splits` asigna guías completas y escribe `{train,val,test}.parquet` y
  `manifest.json` con `write_once`.
- Splits `train`, `val`, `test` con `guide_id` disjuntos; proporciones `80/10/10`
  por registro y por positivos, estratificadas por `label`.
- Tolerancia `max(split_tolerance, mayor cuota de un grupo)`: los grupos son
  indivisibles, así que esa es la cota siempre factible. Un grupo con ≥ 50 % de
  los registros rechaza el holdout salvo `relaxed_split_tolerance` explícito; el
  manifiesto registra `tolerance_mode` y `class_coverage_moves` (ADR-0021).
- `detect_split_leaks` comprueba guías compartidas, pares duplicados, cromosomas
  (si hay holdout), homología de guía y targets casi duplicados
  (`target_identity`, por defecto 0.9), prefiltrados por 8-mers (ADR-0021).
- El manifiesto separa `n_guides` (identificadores) de `n_unique_guide_seqs`
  (unidades independientes reales: en el extracto Tsai, 19 vs 11).
- Agrupación opcional (`homology_identity`, `holdout_chromosomes`): las guías se
  unen por componente conexa si superan el umbral de identidad y, cuando se
  solicita holdout cromosómico, también si comparten cromosoma; el holdout se
  fuerza a `test`; los cromosomas nunca cruzan splits en ese modo. El manifiesto
  registra `grouping` con modo, umbral, holdout y número de grupos.
- Cada split debe contener ambas clases; si no, `prepare_splits` falla.
- `load_splits` verifica que el `seed` del manifiesto coincida con `data.split_seed`
  cuando está declarado (semilla del artefacto de datos) y, si no, con
  `data.seed`. La semilla del trial no invalida un split ya generado
  (ADR-0007, ADR-0027).

**Contrato de `prepare_folds`**

- Requiere `k >= 2` (por defecto `cfg.folds`, entre 2 y 10).
- El split `test` exterior es fijo para todos los folds; `train`/`val` se obtienen particionando los grupos de train+val exteriores en K folds balanceados por registros y positivos.
- Cada fold escribe `folds/fold_{i}/{train,val,test}.parquet` y su `manifest.json`; `folds/manifest.json` resume K, semilla, agrupación y hashes.
- Cada fold verifica guías disjuntas, ambas clases y, si hay agrupación, cromosomas disjuntos.
- `load_splits` lee los Parquet y verifica los SHA-256 del manifiesto.

**Contrato de `build_dataloaders`**

- Tokenizer inyectado: `AutoTokenizer.from_pretrained(..., trust_remote_code=True)`
  (el adaptador real de `tokenization.py`).
- `max_length=128`, `padding="max_length"`, `truncation=True`.
- Es puro: no calcula ni escribe splits ni artefactos.
- `DataLoader` con `shuffle=True` solo en `train`; `worker_init_fn` y `generator`
  derivados de `cfg.seed` mediante `reproducibility.py`.

### 2.2 `Model`

**Responsabilidad:** construir el clasificador DNABERT-2-117M y ejecutar el fine-tuning de C0 con early stopping. La evaluación pura (`evaluate`, `EvalResult`) vive en `evaluation.py` para que `model` y `training` la compartan sin una dependencia circular.

```python
def build_c0(cfg: ModelConfig) -> nn.Module: ...

# evaluation.py, compartido por model y training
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
- Siempre carga el checkpoint real fijado; no hay camino alternativo (ADR-0025).

**Contrato de `evaluate` (`evaluation.py`)**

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
- `adversarial=True` genera ejemplos adversariales por batch con
  `attack.adversarial_input_ids` (requiere `token_space`) antes del paso de
  optimización; el manifiesto registra ataque, epsilon e iteraciones.
- Con `adv_attack="freelb"` se usa `attack.free_adversarial_tokens` y la pérdida
  es la media de la trayectoria, con un solo paso de optimizador y gradientes
  acumulados (`1/K` por variante).
- Con `adv_attack="adfar"` el ejemplo se genera con PGD y la pérdida es
  `CE limpia + beta · (1 − coseno(features limpias, features adversariales))`.
- `sam=True` da un segundo paso forward/backward en el punto más desfavorable
  (`rho`) antes de actualizar; solo está soportado sin AMP.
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

- `TokenSpace` tiene un único adaptador: `HFTokenSpace` (DNABERT-2).
- Solo se sustituyen ids de `candidate_ids` y solo en posiciones cuyo id actual también es candidato: no se tocan tokens especiales (incluido `[UNK]`, que es lo que produce un gap `-`).
- Solo son elegibles los tokens de una base; sustituir un token BPE multi-base cambiaría la longitud alineada y rompería el presupuesto L0.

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
- `adversarial_input_ids()` reutiliza el mismo núcleo FGSM/PGD pero es agnóstico al split: existe para adversarial training sobre `train` y nunca escribe caché.
- `free_adversarial_tokens()` inicia en una perturbación L0 aleatoria sembrada y asciende varios pasos proyectando a la bola L0 limpia; devuelve la trayectoria para la pérdida promediada de FreeLB. Es una adaptación al espacio de tokens, no la KL del paper.
- `attack="discrete"` es FGSM restringido a posiciones factibles: `protected_positions` (por ejemplo, la PAM) nunca se sustituyen, quedan fuera de la puntuación y no cuentan en el presupuesto elegible. La clave de caché las incluye cuando no están vacías.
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
- La definición operativa exacta y su justificación se registran en `docs/adr/0003-synaptic-diversity.md`.
- Devuelve una copia del modelo; no muta C0 in-place.

**Contrato de `apply_homeostasis` (DP3)**

- Regula las salidas de `LayerNorm` y, si no hay, de las activaciones `Tanh`/`GELU`/`ReLU`.
- Ajusta media y varianza por unidad hacia `target_mean` y `target_variance` con coeficiente `λ ∈ [0, 1]`: `λ=0` es no-op y `λ=1` estandariza por completo.
- En entrenamiento normaliza con las estadísticas del batch y las acumula en buffers del `state_dict`; en evaluación usa esas estadísticas congeladas, de modo que los logits no dependen del batch ni del orden (ADR-0026).
- Devuelve una copia con hooks de forward y un registro `observed` de las estadísticas por capa, llenado en cada forward.
- `build_c1` lo aplica al final si `cfg.homeostasis=True`.

### 2.5 `Metrics`

**Responsabilidad:** calcular métricas de robustez de forma nativa y pura. No
delega en GenoArmory: el código vendorizado no expone rutinas de ASR/AUC
utilizables (ADR-0012). No duplica lógica de ataque ni de carga de resultados.

```python
def compute_clean_auc(clean_logits: torch.Tensor, labels: torch.Tensor) -> float: ...

def compute_auprc(logits: torch.Tensor, labels: torch.Tensor) -> float: ...

def compute_ece(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    n_bins: int = 10,
) -> float: ...

def recall_at_fpr(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    max_fpr: float = 0.01,
) -> float: ...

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

**Contrato de `compute_auprc`, `compute_ece` y `recall_at_fpr`**

- `compute_auprc`: average precision con la probabilidad de la clase positiva; exige dos clases.
- `compute_ece`: bins de igual ancho sobre la confianza (máximo softmax) frente a la exactitud; `ECE = Σ_b (n_b/N)·|acc_b − conf_b|`; admite una sola clase.
- `recall_at_fpr`: TPR interpolado sobre la curva ROC en `max_fpr` (por defecto 0.01); exige dos clases y `0 < max_fpr < 1`.
- Las tres son puras y devuelven `float`; no sustituyen al veredicto de H1–H3.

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
  publica ASR ni Delta AUC. Con `--run` repetidas y `--ensemble` combina los
  miembros (C1.3) sobre los mismos artefactos adversariales; un miembro
  inválido invalida el conjunto (ADR-0024). Con `--adapt` evalúa un run con
  TTA/OOD selectivo (C1.2) y un detector ajustado en validación.
- `scripts/06_update_tracking.py` regenera solo el bloque delimitado por los
  marcadores `TRACKING` de inicio y fin (definidos en `tracking.py`); `--check`
  falla si está desactualizado.

---

### 2.6 `Calibration`

**Responsabilidad:** ajustar la confianza post-hoc sin cambiar el ranking y producir bins de fiabilidad. Es puro y agnóstico al split: el llamador ajusta en validación y calibra en test.

```python
def fit_temperature(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    n_bins: int = 10,
    max_iter: int = 50,
) -> TemperatureScaler: ...

def reliability_diagram(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    n_bins: int = 10,
) -> tuple[ReliabilityBin, ...]: ...
```

**Contrato de `fit_temperature`**

- Minimiza la NLL con un único parámetro `T > 0` (LBFGS determinista, `T` acotada a `[0.05, 100]`).
- Exige dos clases.
- Registra ECE antes y después sobre los mismos datos: es un diagnóstico, no una afirmación en held-out.
- `TemperatureScaler.calibrate(logits) = logits / T`; nunca muta la entrada.

**Contrato de `reliability_diagram`**

- Bins de igual ancho; un bin vacío devuelve `confidence=None` y `accuracy=None`, no un cero inventado.
- Admite una sola clase.

---

### 2.7 `Inference`

**Responsabilidad:** comparar condiciones pareadas con la prueba adecuada, medir el tamaño del efecto y corregir por comparaciones múltiples. Es puro y no conoce modelos ni splits.

```python
def jarque_bera_p_value(values) -> float: ...           # normalidad de las diferencias
def paired_t_p_value(before, after) -> float: ...       # t exacta (beta incompleta)
def wilcoxon_signed_rank_p_value(before, after) -> float: ...
def paired_comparison(before, after, *, seed, alpha=0.05) -> PairedComparison: ...
def mean_ci(values, *, seed) -> tuple[float, float]: ...
def holm_bonferroni(p_values, *, labels=None, alpha=0.05) -> tuple[HolmResult, ...]: ...
def hypothesis_verdict(threshold, evidence) -> HypothesisVerdict: ...
```

**Contrato**

- La pantalla de normalidad es Jarque-Bera sobre las diferencias pareadas; con `p >= alpha` se usa la t pareada, si no la Wilcoxon de rangos con signo (exacta hasta n = 16, aproximación normal con corrección de empates después).
- El tamaño del efecto es siempre Cohen's `d_z`; los ceros de la Wilcoxon se descartan y la desviación cero se rechaza explícitamente.
- El IC 95 % de la media es bootstrap percentil sembrado (ADR-0015), no una aproximación normal.
- Holm-Bonferroni devuelve `p` ajustada en el orden original, con rango y rechazo; nunca reduce una `p` ajustada.
- `H1_THRESHOLD`, `H2_THRESHOLD` y `H3_THRESHOLD` son criterios pre-registrados, no resultados. Un veredicto solo es `Se apoya` si se cumple el criterio numérico **y** la prueba es significativa; evidencia faltante produce `No concluyente`, nunca un cero.

---

### 2.8 `Ledger`

**Responsabilidad:** registro de auditoría encadenado por hash, sin secuencias crudas. La secuencia se hashea con HMAC-SHA-256 y una clave; destruir la clave (crypto-shredding) desvincula los registros.

```python
def keyed_sequence_hash(sequence: str, *, key: bytes) -> str: ...
def append_entry(entries, *, sequence_hash, model_version, flags=None) -> LedgerEntry: ...
def verify_chain(entries) -> None: ...
def write_ledger(path, entries, *, force=False) -> Path: ...
def read_ledger(path) -> tuple[LedgerEntry, ...]: ...
```

**Contrato**

- La entrada i encadena `previous_hash = entry_hash(i-1)`; la primera usa un hash génesis de 64 ceros.
- `entry_hash = SHA-256(JSON canónico del payload)`, con `schema_version`, índice, hash de secuencia, versión de modelo, flags y hash previo.
- `verify_chain` comprueba índice, encadenamiento y hash recalculado; cualquier alteración, eliminación o reordenamiento produce `LedgerIntegrityError`.
- `write_ledger` es write-once y escribe JSON Lines; `read_ledger` verifica la cadena al leer.
- Nunca se escribe la secuencia cruda: solo su HMAC.

---

### 2.9 `Runner`

**Responsabilidad:** materializar la matriz condición × semilla × fold, ejecutar cada trial con un ejecutor inyectable, persistir la evidencia y agregar media, desviación e IC por condición, con presupuesto de GPU-h.

```python
def build_trial_matrix(conditions, seeds, folds) -> tuple[TrialSpec, ...]: ...
def run_matrix(specs, execute, *, output_dir, budget_gpu_hours=None, clock=...) -> tuple[TrialRecord, ...]: ...
def aggregate_records(records, *, seed=0, confidence=0.95) -> tuple[AggregateResult, ...]: ...
def parse_condition_plan(value) -> ConditionPlan: ...
def trial_pipeline_payloads(train, *, spec, c1=None, attack=None, splits_dir=None) -> dict[str, dict[str, Any]]: ...
def select_trial_metrics(records, *, epsilon) -> dict[str, float]: ...
```

**Contrato**

- La matriz es el producto cartesiano ordenado y sin duplicados; un `trial_id` inválido o repetido es error.
- `run_matrix` mide el tiempo por trial, escribe `trials/{trial_id}.json` write-once y `aggregates.json`, y lanza `BudgetExceededError` si el acumulado supera el presupuesto (sin borrar la evidencia ya escrita).
- La agregación usa `mean_ci` sembrado (ADR-0015); la desviación es muestral (`ddof=1`) y 0 con un solo trial.
- El ejecutor y el reloj son inyectables: el runner no entrena por sí mismo ni toca GPU en las pruebas.
- Una condición es una ruta de configuración o una cadena `{train, c1, attack}`; `c1` y `attack` se declaran juntos y los directorios de pesos encadenan (C1 lee el C0 del trial y el ataque ataca ese mismo C0).
- `trial_pipeline_payloads` da a cada paso el sufijo del trial en su `exp_id` y comparte semilla y splits; los artefactos adversariales se generan sobre C0 y se transfieren a C1.
- `select_trial_metrics` exige el gate de sanidad del registro limpio y un único registro válido por epsilon: un trial que no lo cumple no entra en la matriz.

---

### 2.10 `Figures`

**Responsabilidad:** convertir JSON de métricas en especificaciones de figura reproducibles y renderizarlas; una figura sin datos se emite como esquema vacío rotulado `N/E`, nunca con valores inventados.

```python
def build_figure_specs(*, metrics=None, predictions=None, calibration=None,
                       ablations=None, risks=None) -> tuple[FigureSpec, ...]: ...
def render_figure(spec: FigureSpec, path: str | Path) -> Path: ...
def figure_manifest(specs, paths) -> tuple[dict[str, Any], ...]: ...
```

**Contrato**

- Seis figuras fijas: ROC (4.2), PR (4.3), calibración (4.4), ASR/ΔAUC (4.5), ablaciones (4.6) y matriz de riesgos (4.7).
- Sin datos, `status="N/E"` y `series` vacía; el render dibuja el texto `N/E` y desactiva los ejes.
- `render_figure` importa matplotlib de forma diferida (dependencia de desarrollo).
- El manifiesto registra `figure_id`, `status`, `source`, ruta y SHA-256 del PNG.

---

### 2.11 `Adaptation`

**Responsabilidad:** detectar entradas fuera de distribución con Mahalanobis y aplicar, solo cuando procede, un paso acotado de adaptación en inferencia (DP4).

```python
def fit_mahalanobis(features, labels, *, quantile=0.95, shrinkage=1e-3) -> MahalanobisDetector: ...
def one_step_tta(logits, *, lr=0.05, min_temperature=0.5, max_temperature=2.0) -> TTAResult: ...
def selective_tta(logits, *, is_ood, confidence=None, confidence_threshold=None, lr=0.05) -> TTAResult: ...
```

**Contrato**

- El detector usa medias por clase y una precisión compartida con regularización; el umbral es el cuantil solicitado de las distancias de referencia.
- TTA ajusta una única temperatura con un paso de descenso de entropía, acotada a `[min, max]`; no muta logits ni modelo.
- `selective_tta` solo se activa si `is_ood` o si la confianza cae por debajo del umbral; en caso contrario devuelve la entrada intacta con `temperature=1.0`.
- La evaluación limpia no se adapta: la decisión de activar pertenece al llamador y queda registrada en `TTAResult.activated`.

---

### 2.12 `Ensemble`

**Responsabilidad:** combinar las salidas de varios miembros y cuantificar su desacuerdo.

```python
def combine_ensemble(members, *, weights=None) -> EnsembleResult: ...
def predictive_entropy(probabilities) -> torch.Tensor: ...
def ensemble_accuracy(result, labels) -> float: ...
def cross_entropy(result, labels) -> float: ...
```

**Contrato**

- Pesos normalizados a suma 1; negativos o suma cero son error.
- `std_probabilities` es la desviación poblacional ponderada entre miembros; `agreement` es la fracción ponderada de miembros cuyo argmax coincide con el del ensemble.
- Todas las funciones son puras y exigen la misma forma `(N, C)`.

---

### 2.13 `Ablations`

**Responsabilidad:** generar la matriz factorial de C1 desde una sola configuración base.

```python
def build_ablations(base, *, tta=True) -> tuple[AblationSpec, ...]: ...
def ablation_plasticity_config(base, spec) -> PlasticityConfig: ...
def ablation_matrix(base, *, tta=True) -> dict[str, dict]: ...
```

**Contrato**

- Cinco condiciones: `C1`, `C1-poda`, `C1-diversidad`, `C1-homeostasis` y `C1-TTA`; cada ablación desactiva exactamente un mecanismo.
- `C1` conserva los valores de la base y el resto preserva todos los campos no ablacionados.
- La matriz es serializable; `scripts/11_build_ablations.py` escribe un YAML resuelto por condición y un manifiesto.
- Los nombres de condición son cerrados: una etiqueta desconocida es error.

---

### 2.14 `Budget`

**Responsabilidad:** contabilidad de GPU-h a priori: `trials × folds × épocas × segundos/época`, por condición y total, con veredicto frente al presupuesto declarado.

```python
def gpu_hours(seconds: float) -> float: ...
def build_budget(entries) -> BudgetTable: ...
def check_budget(table, *, budget_gpu_hours=80.0) -> BudgetVerdict: ...
```

**Contrato**

- `BudgetEntry` valida condición no vacía, enteros positivos y segundos por época > 0.
- La tabla agrega por condición y en total; condiciones duplicadas o lista vacía son error.
- El veredicto reporta `fits`, horas restantes y un factor de reducción `max(1, total / presupuesto)` cuando no cabe.
- Es aritmética planificada, no medición: el runner registra el tiempo real por trial.

---

### 2.15 `Energy`

**Responsabilidad:** estimar kWh y CO₂e a partir de GPU-h y una potencia medida o supuesta; el CO₂e solo se publica si existe un factor de emisión de la red.

```python
def energy_kwh(power_watts, seconds, *, pue=1.0) -> float: ...
def carbon_kg(kwh, grid_intensity_g_per_kwh) -> float: ...
def estimate_energy(gpu_hours, *, power_watts, grid_intensity_g_per_kwh=None, pue=1.0, measured_power=False) -> EnergyEstimate: ...
def estimate_interval(gpu_hours, *, low_power_watts, high_power_watts, pue=1.0) -> tuple[float, float]: ...
```

**Contrato**

- `kWh = W × PUE × s / 3.6e6`; `kg CO₂e = kWh × g/kWh / 1000`.
- Sin factor de emisión, `kg_co2e=None` (N/D), nunca un número inventado.
- `measured_power` distingue medición de supuesto; el reporte lo declara.
- `pue >= 1`, potencias y tiempos no negativos.

---

## 3. Estructura de Directorios

```text
Darwin-s-Finch/
├── ARCHITECTURE.md
├── PLAN.md
├── TASK.md
├── README.md
├── SECURITY.md
├── pyproject.toml
├── requirements.lock
├── uv.lock
├── configs/
│   ├── base.yaml
│   ├── c0_dnabert2.yaml
│   ├── c0_synthetic.yaml
│   ├── c1_synthetic.yaml
│   ├── c1_pruning.yaml
│   └── attacks/
│       ├── fgsm.yaml
│       └── pgd.yaml
├── data/                      # (git-ignored) regenerable desde el crudo
│   ├── raw/
│   │   ├── circle_seq/        # extracto real
│   │   └── circle_seq_synthetic/  # generador sintético determinista
│   ├── processed/
│   │   ├── circle_seq.parquet
│   │   └── circle_seq_synthetic.parquet
│   ├── splits/
│   │   ├── train.parquet
│   │   ├── val.parquet
│   │   ├── test.parquet
│   │   └── manifest.json
│   └── splits_synthetic/     # mismo contrato, datos sintéticos
├── docs/
│   ├── STATUS.md
│   ├── CONTEXT.md
│   └── adr/                   # 0001-… a 0028-…
├── models/                    # (git-ignored)
│   ├── pretrained/
│   │   └── DNABERT-2-117M/
│   ├── c0/
│   │   └── {exp_id}/
│   └── c1/
│       └── {exp_id}/
├── src/
│   └── darwin_ann/
│       ├── __init__.py
│       ├── ablations.py
│       ├── adversarial_eval.py
│       ├── adaptation.py
│       ├── artifacts.py
│       ├── attack.py
│       ├── audit.py
│       ├── budget.py
│       ├── c1.py
│       ├── calibration.py
│       ├── config.py
│       ├── data.py
│       ├── device.py
│       ├── energy.py
│       ├── evaluation.py
│       ├── ensemble.py
│       ├── figures.py
│       ├── inference.py
│       ├── ledger.py
│       ├── metrics.py
│       ├── metrics_report.py
│       ├── model.py
│       ├── model_card.py
│       ├── plasticity.py
│       ├── provenance.py
│       ├── reproducibility.py
│       ├── runs.py
│       ├── runner.py
│       ├── sbom.py
│       ├── tokenization.py
│       ├── tracking.py
│       ├── training.py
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
│   ├── 06_update_tracking.py
│   ├── 07_model_card.py
│   ├── 08_generate_sbom.py
│   ├── 09_run_matrix.py
│   ├── 10_generate_figures.py
│   ├── 11_build_ablations.py
│   ├── 12_gpu_budget.py
│   ├── 13_energy_report.py
│   ├── 14_audit_deps.py
│   └── 15_ingest_circle_seq.py
├── results/                   # (git-ignored) write-once
│   ├── adversarial/
│   │   ├── {cache_key}.pt
│   │   ├── {cache_key}.json
│   │   └── attack_runs/{exp_id}.json
│   ├── metrics/
│   │   └── {metric_id}.json
│   ├── checkpoints/
│   └── runs/
│       └── {exp_id}/
│           ├── run_manifest.json
│           ├── metrics.json
│           ├── resolved_config.yaml
│           └── training_history.json
└── tests/
    ├── test_*.py               # 33 archivos de contrato
    ├── conftest.py
    └── support.py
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
3. **Splits y folds agrupados.** Asignar grupos completos por secuencia única de guía (homología y cromosoma opcionales) a `train`/`val`/`test`; derivar negativos por partición; escribir manifiestos v2 con hashes que `load_splits` verifica junto con el contrato. El protocolo primario es 80/10/10; K-fold es análisis secundario.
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

La tabla se autogenera con `scripts/06_update_tracking.py` a partir de `results/metrics/*.json`. El script escribe únicamente entre los marcadores `TRACKING` de inicio y fin que aparecen debajo; el resto del documento no se toca. Con `--check`, falla si la tabla está desactualizada.

<!-- TRACKING:START -->
| ID Experimento | Modelo (C0/C1) | Ataque (None/FGSM/PGD) | Epsilon | Iteraciones | Clean AUC | ASR | Delta AUC | Estado (Pendiente/En curso/Completado) |
|---|---|---|---|---|---|---|---|---|
| ENSEMBLE-EXP-REAL-TRACE-EXP-C1.0-REAL-TRACE-EXP-C1.1-REAL-TRACE | Ensemble | None | 0 | 0 | 0.673 | 0.000 | 0.000 | Completado |
| ENSEMBLE-EXP-REAL-TRACE-EXP-C1.0-REAL-TRACE-EXP-C1.1-REAL-TRACE-FGSM-e0.2-i1 | Ensemble | FGSM | 0.2 | 1 | 0.673 | 0.000 | -0.026 | Completado |
| ENSEMBLE-EXP-REAL-TRACE-EXP-C1.0-REAL-TRACE-EXP-C1.1-REAL-TRACE-FGSM-e0.3-i1 | Ensemble | FGSM | 0.3 | 1 | 0.673 | 0.000 | -0.026 | Completado |
| ENSEMBLE-EXP-REAL-TRACE-EXP-C1.0-REAL-TRACE-EXP-C1.1-REAL-TRACE-FGSM-e0.5-i1 | Ensemble | FGSM | 0.5 | 1 | 0.673 | 0.000 | -0.026 | Completado |
| ENSEMBLE-EXP-REAL-TRACE-EXP-C1.0-REAL-TRACE-EXP-C1.1-REAL-TRACE-V2 | Ensemble | None | 0 | 0 | 0.725 | 0.000 | 0.000 | Completado |
| ENSEMBLE-EXP-REAL-TRACE-EXP-C1.0-REAL-TRACE-EXP-C1.1-REAL-TRACE-V2-FGSM-e0.01-i1 | Ensemble | FGSM | 0.01 | 1 | 0.725 | 0.000 | 0.055 | Completado |
| ENSEMBLE-EXP-REAL-TRACE-EXP-C1.0-REAL-TRACE-EXP-C1.1-REAL-TRACE-V2-FGSM-e0.05-i1 | Ensemble | FGSM | 0.05 | 1 | 0.725 | 0.000 | 0.055 | Completado |
| ENSEMBLE-EXP-REAL-TRACE-EXP-C1.0-REAL-TRACE-EXP-C1.1-REAL-TRACE-V2-FGSM-e0.1-i1 | Ensemble | FGSM | 0.1 | 1 | 0.725 | 0.000 | 0.055 | Completado |
| EXP-C1.0-REAL-TRACE | C1 | None | 0 | 0 | 0.781 | 0.000 | 0.000 | Completado |
| EXP-C1.0-REAL-TRACE-FGSM-e0.2-i1 | C1 | FGSM | 0.2 | 1 | 0.781 | 0.000 | 0.043 | Completado |
| EXP-C1.0-REAL-TRACE-FGSM-e0.3-i1 | C1 | FGSM | 0.3 | 1 | 0.781 | 0.000 | 0.043 | Completado |
| EXP-C1.0-REAL-TRACE-FGSM-e0.5-i1 | C1 | FGSM | 0.5 | 1 | 0.781 | 0.000 | 0.043 | Completado |
| EXP-C1.1-REAL-TRACE | C1 | None | 0 | 0 | 0.521 | 0.000 | 0.000 | Completado |
| EXP-C1.1-REAL-TRACE-ADAPTED | C1 | None | 0 | 0 | 0.521 | 0.000 | 0.000 | Completado |
| EXP-C1.1-REAL-TRACE-ADAPTED-FGSM-e0.2-i1 | C1 | FGSM | 0.2 | 1 | 0.521 | 0.000 | -0.067 | Completado |
| EXP-C1.1-REAL-TRACE-ADAPTED-FGSM-e0.3-i1 | C1 | FGSM | 0.3 | 1 | 0.521 | 0.000 | -0.067 | Completado |
| EXP-C1.1-REAL-TRACE-ADAPTED-FGSM-e0.5-i1 | C1 | FGSM | 0.5 | 1 | 0.521 | 0.000 | -0.067 | Completado |
| EXP-C1.1-REAL-TRACE-FGSM-e0.2-i1 | C1 | FGSM | 0.2 | 1 | 0.521 | 0.000 | -0.067 | Completado |
| EXP-C1.1-REAL-TRACE-FGSM-e0.3-i1 | C1 | FGSM | 0.3 | 1 | 0.521 | 0.000 | -0.067 | Completado |
| EXP-C1.1-REAL-TRACE-FGSM-e0.5-i1 | C1 | FGSM | 0.5 | 1 | 0.521 | 0.000 | -0.067 | Completado |
| EXP-C1.1-REAL-TRACE-V2 | C1 | None | 0 | 0 | 0.642 | 0.000 | 0.000 | Completado |
| EXP-C1.1-REAL-TRACE-V2-ADAPTED | C1 | None | 0 | 0 | 0.642 | 0.000 | 0.000 | Completado |
| EXP-C1.1-REAL-TRACE-V2-ADAPTED-FGSM-e0.01-i1 | C1 | FGSM | 0.01 | 1 | 0.642 | 0.000 | 0.122 | Completado |
| EXP-C1.1-REAL-TRACE-V2-ADAPTED-FGSM-e0.05-i1 | C1 | FGSM | 0.05 | 1 | 0.642 | 0.000 | 0.122 | Completado |
| EXP-C1.1-REAL-TRACE-V2-ADAPTED-FGSM-e0.1-i1 | C1 | FGSM | 0.1 | 1 | 0.642 | 0.000 | 0.122 | Completado |
| EXP-C1.1-REAL-TRACE-V2-FGSM-e0.01-i1 | C1 | FGSM | 0.01 | 1 | 0.642 | 0.000 | 0.122 | Completado |
| EXP-C1.1-REAL-TRACE-V2-FGSM-e0.05-i1 | C1 | FGSM | 0.05 | 1 | 0.642 | 0.000 | 0.122 | Completado |
| EXP-C1.1-REAL-TRACE-V2-FGSM-e0.1-i1 | C1 | FGSM | 0.1 | 1 | 0.642 | 0.000 | 0.122 | Completado |
| EXP-C1.1-REAL-TRACE-V2-FGSM-e0.2-i1 | C1 | FGSM | 0.2 | 1 | 0.642 | 0.000 | 0.122 | Completado |
| EXP-C1.1-REAL-TRACE-V2-FGSM-e0.3-i1 | C1 | FGSM | 0.3 | 1 | 0.642 | 0.000 | 0.122 | Completado |
| EXP-C1.1-REAL-TRACE-V2-FGSM-e0.5-i1 | C1 | FGSM | 0.5 | 1 | 0.642 | 0.000 | 0.122 | Completado |
| EXP-REAL-TRACE | C0 | None | 0 | 0 | 0.819 | 0.000 | 0.000 | Completado |
| EXP-REAL-TRACE-FGSM-e0.2-i1 | C0 | FGSM | 0.2 | 1 | 0.819 | 0.000 | 0.039 | Completado |
| EXP-REAL-TRACE-FGSM-e0.3-i1 | C0 | FGSM | 0.3 | 1 | 0.819 | 0.000 | 0.039 | Completado |
| EXP-REAL-TRACE-FGSM-e0.5-i1 | C0 | FGSM | 0.5 | 1 | 0.819 | 0.000 | 0.039 | Completado |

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
