# TASK.md — Backlog ejecutable de Darwin-Finch

> Ejecución de [`PLAN.md`](PLAN.md). Cada tarea es una **rebanada vertical**:
> deja el repositorio ejecutable, probado y documentado. La verdad de lo
> implementado se actualiza en [`docs/STATUS.md`](docs/STATUS.md) al cerrar.
>
> Leyenda: `[x]` cerrada · `[ ]` pendiente · `[~]` en curso · `[!]` bloqueada.
> Tipo: **AFK** (sin intervención humana) · **HITL** (requiere decisión, acceso o firma).

**Resumen:** 50 tareas · 45 cerradas · 4 pendientes · 1 en curso (T-602) · de las pendientes, 4 bloqueadas por resultados o entrega (T-701, T-702b, T-703, T-704).

---

## 1. Cerrado: fases 0–5 (verificado)

| Fase | Alcance | Estado | Evidencia |
|---|---|---|---|
| 0 | Higiene, Git, docs, gates | Cerrada | `ruff`, `pytest`, historial de commits |
| 1 | C0: `Data` + `Model` + configuración + runs | Cerrada | `test_data.py`, `test_model.py`, `test_runs.py` |
| 2 | `Attack` FGSM/PGD | Cerrada | `test_attack.py` (13), ADR-0010 |
| 3 | `Plasticity` (C1) | Cerrada | `test_plasticity.py` (14), `test_c1.py` (11), ADR-0001/0003/0004 |
| 4 | `Metrics` + tracking | Cerrada | `test_metrics.py` (12), `test_metrics_report.py` (10), ADR-0012/0015 |
| 5 | Integración, lock con hashes, CI | Cerrada | 195 pruebas rápidas, `ruff` limpio, CI de dos lanes |

Cerradas también por evidencia, no por fase:

- [x] **T-001 · Crear `PLAN.md` y `TASK.md`** `AFK` — este documento y su plan.

---

## 2. E0 · Deuda inmediata y documentación

- [x] **T-002 · Corregir la deriva de `ARCHITECTURE.md`** `AFK`
  - Depende de: nada.
  - Aceptación: §1 coincide con `pyproject.toml` (sin `datasets`, `accelerate`, `peft`, `mlflow`, `scipy` si no están); árbol de directorios con ADR 0001–0016 y rutas `*_mock` reales; sin afirmaciones de módulos inexistentes.
  - Archivos: `ARCHITECTURE.md`.
  - Evidencia: stack, restricciones de resolución, árbol de directorios y módulos actualizados; `evaluation.py` documentado.

- [x] **T-003 · Actualizar `docs/STATUS.md`** `AFK`
  - Depende de: nada.
  - Aceptación: fecha actual, estado de las 5 fases, resultados reales de la línea base (195/1), contratos nuevos (C1 recovery, incertidumbre) y deuda pendiente sin duplicados.
  - Archivos: `docs/STATUS.md`.
  - Evidencia: sección "Mantenimiento 2026-12-18" con el refactor de `evaluation.py` y la verificación.

- [x] **T-004 · ADR de nomenclatura canónica** `HITL`
  - Depende de: nada.
  - Aceptación: ADR que decide un nombre de producto y su relación con `darwin_ann` (paquete), `Darwin-ANN` (README) y `Darwin-Finch` (tesis); término añadido a `docs/CONTEXT.md`; README y tesis alineados.
  - Archivos: `docs/adr/0016-canonical-name.md`, `docs/CONTEXT.md`, `README.md`.
  - Evidencia: Darwin-Finch canónico; `darwin-ann`/`darwin_ann` quedan como identificadores técnicos.

- [x] **T-005 · Endurecer CI** `AFK`
  - Depende de: nada.
  - Aceptación: GitHub Actions referenciadas por SHA de commit con comentario de versión; gate de cobertura (≥ 80 % en `src/darwin_ann`, excluyendo `vendor/`) que falle el job; `uv audit` sigue informativo y documentado.
  - Archivos: `.github/workflows/ci.yml`, `.github/workflows/slow.yml`, `pyproject.toml`.
  - Evidencia: checkout `11d5960`, setup-uv `d0cc045`, cache `0057852`; `pytest-cov==7.1.0`; cobertura medida 88.81 %.

- [x] **T-006 · Romper la dependencia `model ↔ training`** `AFK`
  - Depende de: T-002.
  - Aceptación: `training.py` no importa `model.py`; la evaluación pura vive en `evaluation.py` y ambos la comparten; `python -c "import darwin_ann"` funciona; suite verde sin cambiar comportamiento.
  - Archivos: `src/darwin_ann/evaluation.py`, `model.py`, `training.py`, `c1.py`, `__init__.py`.
  - Evidencia: 195 pruebas verdes; grafo de imports acíclico a nivel de módulo.

- [ ] **T-007 · Migrar `transformers` a 5.x y cerrar los avisos aceptados** `AFK` · depende: T-701
  - Depende de: T-701. Los 33 manifiestos de trials ya ejecutados comparten `requirements_lock_sha256 = b39ed320…`; cambiar el lock en medio de la matriz rompería la comparación pre-registrada entre los 14 trials existentes y los 36 restantes.
  - Aceptación: `transformers` 5.x en `pyproject.toml`, `uv.lock` y `requirements.lock` regenerados (ADR-0013), subconjunto de tests de carga/tokenización/inferencia con el checkpoint real de DNABERT-2 en verde (código remoto), `scripts/14_audit_deps.py` sin avisos de `transformers` o allowlist reducida a los que sigan vigentes, `SECURITY.md` y `security/audit-allowlist.json` actualizados, suite completa verde.
  - Archivos: `pyproject.toml`, `uv.lock`, `requirements.lock`, `security/audit-allowlist.json`, `SECURITY.md`.
  - Evidencia: pendiente. Mientras tanto, los avisos de la rama 4.x (incluido `GHSA-p9cj-vqc4-6qf6`, fix 5.25.0) viven en la allowlist fechada con revisión 2027-01-31; si `5.x` rompe el código remoto de DNABERT-2, revertir y documentar la incompatibilidad con evidencia reproducible.

---

## 3. E1 · Datos reales y evaluación anti-leakage

- [x] **T-101 · Congelar el extracto real de CIRCLE-Seq** `HITL`
  - Depende de: acceso institucional a los datos.
  - Aceptación: extracto con versión, fecha, tamaño, licencia y SHA-256 registrados en un manifiesto; ninguna secuencia se sube al repo; la tesis cita la misma versión.
  - Archivos: `data/raw/circle_seq/` (ignorado), `docs/DATASET.md`.
  - Evidencia: Tsai et al. (2017) normalizada y validada (5549 sitios, 19 `guide_id`, 11 secuencias únicas, SHA-256 `52f7064a…8948`); fuente sin licencia explícita, conservada como validación cruzada. Fuente primaria NAR 2020 (Yan et al.) descargada completa: 37 715 424 bytes, SHA-256 `a25e959b…f1e`, CC BY 4.0, tabla con SHA-256 `c16498a6…5b6a`. Versión `yan2020-benchmark-2020-11-02` en `docs/DATASET.md`, `configs/c0_dnabert2.yaml` y en la tesis v4.2 (párrafo de datos y referencia Yan et al., 2020). Ninguna secuencia se versiona.

- [x] **T-102 · Split anti-leakage por homología y cromosoma** `AFK`
  - Depende de: T-101 (o un mock extendido con cromosomas).
  - Aceptación: clústeres de homología calculados antes del split (identidad o k-mers, umbral en ADR); ningún clúster ni cromosoma de test aparece en train/val; el manifiesto registra clústeres y proporciones; prueba que falle si se cruza un `guide_id`.
  - Archivos: `src/darwin_ann/data.py`, `tests/test_data.py`, ADR nuevo.
  - Evidencia: agrupación por componente conexa (cromosoma ∪ homología Hamming), holdout cromosómico forzado a `test`, `grouping` en el manifiesto y verificación de cromosomas disjuntos; ADR-0017 y 7 pruebas nuevas.

- [x] **T-103 · Validación cruzada K=5 agrupada** `AFK`
  - Depende de: T-102.
  - Aceptación: 5 folds guía/clúster-disjuntos, estratificados; cada fold produce manifiesto propio; la media y la desviación se agregan por condición; K configurable.
  - Archivos: `src/darwin_ann/data.py`, `configs/`, scripts, tests.
  - Evidencia: `prepare_folds` con test exterior fijo, partición balanceada de grupos, manifiestos por fold y resumen, `folds` en `DataConfig` y `scripts/01`; 8 pruebas nuevas.

- [x] **T-104 · Dataset card y manifiesto de datos** `AFK`
  - Depende de: T-101.
  - Aceptación: `docs/DATASET.md` con motivación, composición, proceso, sesgos conocidos, uso previsto y licencia; hash y versión en el manifiesto; sin secuencias biológicas reales manipulables.
  - Archivos: `docs/DATASET.md`, `src/darwin_ann/runs.py`.
  - Evidencia: card completa con fuente, DOI, licencia CC BY 4.0, hashes, composición, cuarentena, sesgos y usos; `DataConfig.dataset_version` se propaga a `build_data_provenance` (prueba en `tests/test_provenance.py`) y al manifiesto del run; sin secuencias en el repo.

- [x] **T-105 · Política de negativos** `AFK`
  - Depende de: T-101.
  - Aceptación: negativos reales si existen; los generados se crean antes del entrenamiento con semilla registrada; auditoría de balance por split y por cromosoma; prohibido generarlos dentro del bucle de entrenamiento.
  - Archivos: `src/darwin_ann/data.py`, `scripts/01_prepare_data.py`.
  - Evidencia: `sources.generate_negatives`/`build_labeled_dataset` (ADR-0020), política `cross_guide` con mutación ≥ 2, ratio y semilla; partición real 11098 registros (8480/1064/1554) validada y manifiesto con hash. Balance 0.50 en los tres splits. Limitación declarada: test con una sola guía y unidad de independencia a nivel de guía.

- [x] **T-106 · Prueba de fuga entre particiones** `AFK`
  - Depende de: T-102.
  - Aceptación: test que falla ante duplicados exactos, guías compartidas, clústeres homólogos o cromosoma cruzado; se ejecuta en CI.
  - Archivos: `tests/test_data.py`.
  - Evidencia: `detect_split_leaks` en `data.py` (guías, pares duplicados, cromosomas y homología) integrado al contrato de split; 6 pruebas nuevas en CI. Hallazgo: con datos reales las guías abarcan muchos cromosomas, así que la unión por cromosoma solo aplica con holdout explícito (ADR-0017 revisado).

- [x] **T-107 · Unidad de independencia por secuencia de guía** `AFK`
  - Aceptación: una misma `guide_seq` bajo varios `guide_id` nunca cruza particiones; los donantes de negativos excluyen la misma secuencia; los manifiestos separan `n_guides`, `n_unique_guide_seqs` y `n_groups`.
  - Archivos: `src/darwin_ann/data.py`, `src/darwin_ann/sources.py`, `tests/test_data.py`, `tests/test_sources.py`.
  - Evidencia: `_build_split_groups` une por secuencia normalizada; `generate_negatives` exige dos secuencias distintas y excluye donantes de la misma; `detect_split_leaks` reporta `guide_seq` compartido; 4 pruebas nuevas.

- [x] **T-108 · Negativos por partición con IDs únicos** `AFK`
  - Aceptación: IDs de negativos direccionados por contenido, sin colisiones entre particiones; derivación solo desde positivos; ratio realizado registrado en el manifiesto.
  - Archivos: `src/darwin_ann/sources.py`, `src/darwin_ann/data.py`, `tests/test_sources.py`.
  - Evidencia: `_negative_record_id` (SHA-256 del par), `build_labeled_dataset` conserva filas existentes y deriva solo de `label=1`, manifiesto con `negatives.per_split` y `realized_ratio`; 2 pruebas nuevas.

- [x] **T-109 · Folds con negativos y contrato común** `AFK`
  - Aceptación: `plan_folds`/`prepare_folds` aceptan la política; los negativos se derivan por fold tras la partición; contrato común de clases, guías/secuencias disjuntas, fugas de target e IDs únicos; el plan no escribe.
  - Archivos: `src/darwin_ann/data.py`, `tests/test_data.py`.
  - Evidencia: `FoldPlan`, `plan_folds` y `_check_common_contract`; prueba de folds con negativos y manifiesto v2; sin escrituras en `plan_*`.

- [x] **T-110 · Manifiesto v2 y validación al cargar** `AFK`
  - Aceptación: un manifiesto v1 se rechaza; al cargar se validan semilla, agrupación, ratios, tolerancia y contrato; los grupos se recalculan desde los datos, no se confían del manifiesto.
  - Archivos: `src/darwin_ann/data.py`, `tests/test_data.py`.
  - Evidencia: `_SPLIT_SCHEMA_VERSION = 2`, `load_splits` con `_check_manifest_grouping` y `_check_split_contract`/`_check_common_contract`; pruebas de manifiesto legado y de agrupación distinta.

- [x] **T-111 · Configuración real del protocolo y modo `--check`** `AFK`
  - Aceptación: la configuración real declara agrupación, negativos, gate de grupos, folds y directorio versionado; `--check` imprime la viabilidad en JSON y no escribe splits ni folds.
  - Archivos: `configs/c0_dnabert2.yaml`, `scripts/01_prepare_data.py`, `tests/test_end_to_end.py`.
  - Evidencia: `c0_dnabert2` con `homology_identity: 0.8`, `min_holdout_groups: 2`, `folds: 1` (K=5 infactible con 16 grupos; K=4 válido), negativos y `splits_dir` versionado; `--check` con `plan_splits`/`plan_folds`; prueba e2e de `--check` sin artefactos.

- [x] **T-112 · Ampliación NAR 2020 y regeneración del split real 80/10/10** `HITL`
  - Depende de: T-101.
  - Aceptación: conjunto curado NAR 2020 descargado, validado y congelado con licencia, versión y SHA-256; `--check` supera el gate (≥2 grupos en `val`/`test`, ambas clases, sin fugas); split real regenerado en un directorio nuevo; dataset card actualizada.
  - Archivos: `data/raw/` (ignorado), `docs/DATASET.md`, `configs/c0_dnabert2.yaml`.
  - Evidencia: suplemento completo CC BY 4.0; `--check` con `exit 0`; split `data/splits/protocol-80-10-10` 12/2/2 grupos (54 317/6 848/6 710), ambas clases, sin fugas a identidad 0.9, manifiesto v2 con `realized_ratio` 360.04; cuarentena determinista de 161 targets documentada en ADR-0023. K=5 infactible con 16 grupos; K=4 es el mayor válido.

- [x] **T-113 · Rigor estadístico por grupo y pre-registro** `AFK`
  - Depende de: T-109.
  - Aceptación: intervalos de confianza por grupo de guía/fold (no por registro), definición de ASR con denominador clean-correct, umbrales H1–H3 y corrección de Holm pre-registrados y alineados entre código y tesis.
  - Archivos: `src/darwin_ann/metrics.py`, `src/darwin_ann/inference.py`, `tests/`, tesis v4.2.
  - Evidencia: `bootstrap_attack_intervals(..., groups=...)` remuestrea grupos completos y declara `unit`/`n_groups`; ASR sin aciertos limpios es `None`; `aggregate_records` agrega por fold; H2 exige margen de AUC limpio y H3 usa `p <= 0.05`; prueba de congruencia criterio↔campo; ADR-0022. Tesis v4.2 pendiente (T-702a).

---

## 4. E2 · Modelo, baselines y plasticidad completa

### Baselines de la literatura

- [x] **T-201 · Baseline AdvTrain estándar** `AFK` · depende: T-103
  - Aceptación: reutiliza FGSM/PGD nativos; mismo split, misma caché, mismos trials; registrado como condición `AdvTrain` con manifiesto propio.
  - Evidencia: `attack.adversarial_input_ids` reutiliza el núcleo FGSM/PGD sin restricción de split; `TrainConfig.adversarial/adv_attack/adv_epsilon/adv_iterations`; `configs/advtrain_mock.yaml` (`EXP-ADVTRAIN-MOCK`); el manifiesto registra los parámetros; 6 pruebas nuevas.
- [x] **T-202 · Baseline FreeLB** `AFK` · depende: T-201
  - Aceptación: perturbación libre multi-paso en embeddings; mismos criterios de procedencia y métricas que T-201.
  - Evidencia: `attack.free_adversarial_tokens` (inicio L0 aleatorio sembrado, ascenso multi-paso proyectado, trayectoria promediada), `TrainConfig.adv_steps`, `configs/freelb_mock.yaml` y pérdida promediada con gradientes `1/K`; 4 pruebas. La variante es token-space, documentada como adaptación conceptual.
- [x] **T-203 · Baseline ADFAR** `AFK` · depende: T-201
  - Aceptación: regularización de diversidad de características; reproducible por semilla; documentado en ADR.
  - Evidencia: `adv_attack: adfar` en `TrainConfig`; pérdida `CE limpia + β·(1 − coseno)` con `adv_beta`; `configs/adfar_mock.yaml`; el manifiesto registra β; 2 pruebas (manifiesto y validación).
- [x] **T-204 · Baseline Robust SAM** `AFK` · depende: T-201
  - Aceptación: pasos de ascenso/descenso SAM; presupuesto GPU registrado; sin degradar la interfaz de evaluación.
  - Evidencia: `sam`/`sam_rho` en `TrainConfig`; `_sam_perturb`/`_sam_restore` con dos pasos forward/backward; `configs/sam_mock.yaml`; el manifiesto registra `sam` y `sam_rho`; 2 pruebas. Limitación declarada: SAM no soportado con AMP.
- [x] **T-205 · Runner factorial de ablaciones** `AFK` · depende: T-301, T-302, T-303
  - Aceptación: condiciones `C1 − poda`, `C1 − diversidad`, `C1 − homeóstasis`, `C1 − TTA`; una sola configuración matriz (YAML) genera todas; cada una con manifiesto y métricas comparables.
  - Evidencia: `ablations.py` (5 condiciones, una sola desactivación por ablación, matriz serializable), `scripts/11_build_ablations.py` (5 YAML + manifiesto desde `configs/c1_mock.yaml`) y `trial_config_payload` reutilizable; 8 pruebas.

### Plasticidad completa

- [x] **T-301 · Homeóstasis (DP3)** `AFK` · depende: nada
  - Aceptación: regulación de media/varianza de activaciones con λ explícito; parámetros propios; no muta C0; pruebas de determinismo y de no fuga entre capas; ADR.
  - Evidencia: `apply_homeostasis` con hooks sobre LayerNorm o activaciones, `observed` por capa, `λ=0` no-op, integrado en `build_c1`; 5 pruebas.
- [x] **T-302 · TTA de un paso + OOD Mahalanobis (DP4)** `AFK` · depende: T-301
  - Aceptación: TTA activada solo por OOD/umbral; desactivada en evaluación limpia; el umbral se fija en validación y se congela; métricas antes/después.
  - Evidencia: `adaptation.py` con `fit_mahalanobis` (umbral por cuantil), `one_step_tta` (temperatura única acotada, entropía antes/después) y `selective_tta` (no-op si no hay OOD ni baja confianza); 8 pruebas.
- [x] **T-303 · Ensemble de 3 modelos** `AFK` · depende: T-301
  - Aceptación: media y desviación de logits; procedencia de cada miembro; comparación con el modelo único; sin compartir estado mutable.
  - Evidencia: `ensemble.py` con `combine_ensemble` (media ponderada, desviación poblacional, acuerdo), `predictive_entropy`, `ensemble_accuracy` y `cross_entropy`; 6 pruebas.
- [x] **T-304 · ADR de semántica de C1** `HITL` · depende: T-301, T-302, T-303
  - Aceptación: decide si C1 es incremental (C1.0 poda+diversidad, C1.1 +homeostasis…) o el modelo completo; la tesis y `CONTEXT.md` usan la misma definición; sin ambigüedad en Tabla M.1.
  - Evidencia: ADR-0018 decide C1 como familia con etiquetas C1.0–C1.3; `CONTEXT.md` actualizado con la misma definición.
- [x] **T-305 · Ataque discreto biológicamente factible** `AFK` · depende: T-102
  - Aceptación: sustituciones que respetan alfabeto, longitud, PAM y restricciones de la guía; presupuesto L0; mismo contrato de caché y procedencia; ASR comparable con FGSM/PGD.
  - Evidencia: `attack="discrete"` con `protected_positions` (PAM) fuera de puntuación y presupuesto, incluida en la clave de caché; `run_discrete_attack`; 4 pruebas.
- [x] **T-206 · Decidir extracción de caché/token space de `attack.py`** `HITL` · depende: T-305
  - Aceptación: si `attack.py` supera un umbral acordado (líneas o responsabilidades), ADR que justifique extraer `attack_cache.py` y `token_space.py`; si no, se documenta la decisión de no refactorizar.
  - Evidencia: ADR-0019. `attack.py` mide 1031 líneas y 22 funciones; `TokenSpace` ya vive en `tokenization.py`. Decisión: no extraer ahora, con disparadores falsables (1200 líneas, segundo consumidor de caché o 30 % del tiempo de tests) para revisar tras T-701.

---

## 5. E3 · Métricas y estadística

- [x] **T-401 · Métricas completas y definiciones canónicas** `AFK` · depende: nada
  - Aceptación: AUPRC, ECE y recall@FPR ≤ 1 % implementados y probados; ASR documentada con denominador = aciertos limpios (igual que la tesis); una sola definición por métrica en `CONTEXT.md`.
  - Evidencia: `compute_auprc`, `compute_ece`, `recall_at_fpr` con 9 pruebas nuevas; definiciones en `CONTEXT.md`; ECE admite una sola clase, AUPRC y recall exigen dos.
- [x] **T-402 · Calibración y curvas** `AFK` · depende: T-401
  - Aceptación: temperature scaling ajustado en validación; diagrama de fiabilidad y ECE antes/después; sin fuga al test.
  - Evidencia: `calibration.py` con `fit_temperature` (LBFGS determinista, T acotada) y `reliability_diagram`; 9 pruebas que verifican reducción de ECE en held-out, dirección de T y bins con `None` en vacíos.
- [x] **T-403 · Estadística inferencial** `AFK` · depende: T-401
  - Aceptación: Holm-Bonferroni o FDR, tamaño del efecto y prueba t o no paramétrica según normalidad; IC 95 % por condición; umbral H3 pre-registrado y separado por hipótesis (H1, H2, H3).
  - Evidencia: `inference.py` con Jarque-Bera, t pareada exacta (beta incompleta), Wilcoxon exacta hasta n=16, `d_z`, IC bootstrap y Holm-Bonferroni; `H1_THRESHOLD`, `H2_THRESHOLD` y `H3_THRESHOLD` con veredicto de tres estados; 19 pruebas.
- [x] **T-404 · Runner multi-semilla (≥ 10 trials)** `AFK` · depende: T-103, T-403
  - Aceptación: un comando ejecuta la matriz condición × trial × fold; agrega media, DE e IC; guarda cada trial; presupuesto de GPU-h por trial.
  - Evidencia: `runner.py` (matriz ordenada, `run_matrix` con ejecutor y reloj inyectables, `aggregate_records`, presupuesto), `scripts/09_run_matrix.py` (plan por defecto, `--execute` con subprocess) y `configs/matrix_mock.yaml`; 12 pruebas. La ejecución de la matriz real es T-701.
- [x] **T-405 · Figuras reproducibles** `AFK` · depende: T-404
  - Aceptación: ROC/PR, calibración, ASR/ΔAUC y ablaciones generadas desde JSON, no a mano; cada figura con hash y datos fuente; las N/E se renderizan como esquema vacío rotulado.
  - Evidencia: `figures.py` con 6 especificaciones fijas (4.2–4.7), render perezoso de matplotlib, esquema `N/E` rotulado y manifiesto con SHA-256; `scripts/10_generate_figures.py`; 9 pruebas.

---

## 6. E4 · Presupuesto y sostenibilidad

- [x] **T-501 · Contabilidad GPU-h** `AFK` · depende: T-404
  - Aceptación: tabla trials × folds × épocas × tiempo/época = GPU-h; suma ≤ 60–80 h o regla de reducción justificada; por condición y total; registrada por run.
  - Evidencia: `budget.py` + `scripts/12_gpu_budget.py` + `configs/budget_mock.yaml`; la matriz de 10 condiciones × 10 trials × 5 folds × 3 épocas × 90 s = **37.5 GPU-h**, dentro de 80 con 42.5 h restantes; factor de reducción si excede; 8 pruebas.
- [x] **T-502 · Energía y CO₂e** `AFK` · depende: T-501
  - Aceptación: kWh a partir de potencia medida o estimada; factor de emisión de la red citado y fechado; CO₂e con incertidumbre declarada; `N/D` si no hay medición.
  - Evidencia: `energy.py` y `scripts/13_energy_report.py`; 37.5 GPU-h × 120 W = 4.5 kWh (rango 3.0–5.25 kWh); CO₂e = `N/D` mientras no haya factor oficial, 1.8 kg solo con el ejemplo de 400 g/kWh; 8 pruebas.

---

## 7. E5 · Gobernanza y privacidad

- [x] **T-601 · Generador de model card** `AFK` · depende: T-001
  - Aceptación: `docs/MODEL_CARD.md` generado desde el manifiesto del run (uso previsto, limitaciones, métricas, datos, consideraciones éticas); sin afirmar conformidad.
  - Evidencia: `model_card.py` + `scripts/07_model_card.py`; 7 pruebas (secciones, determinismo, `N/E`, sin conformidad, datos sintéticos).
- [~] **T-602 · DPIA y memo de clasificación** `HITL` · depende: T-104
  - Aceptación: plantilla DPIA con riesgos, medidas y responsable; memo MDR/EU AI Act como *gap assessment*, no como conformidad; marcas `[PENDIENTE: firma]` justificadas.
  - Evidencia parcial: `docs/DPIA.md` y `docs/CLASSIFICATION_MEMO.md` redactados; la firma del autor se registró como aceptada el 2026-12-18. Falta la revisión institucional/legal.
- [x] **T-603 · Ledger mínimo de auditoría** `AFK` · depende: T-601
  - Aceptación: registros encadenados por hash de secuencia (nunca la secuencia cruda), versión de modelo y flags; verificación de integridad; borrado criptográfico documentado.
  - Evidencia: `ledger.py` con HMAC-SHA-256 de secuencia, cadena de hashes, verificación fail-closed, JSONL write-once y lectura verificada; 14 pruebas.
- [x] **T-604 · SBOM e inventario de licencias** `AFK` · depende: nada
  - Aceptación: SBOM (CycloneDX o SPDX) del entorno bloqueado; licencias de dependencias y del vendor; sin dependencias huérfanas.
  - Evidencia: `sbom.py` + `scripts/08_generate_sbom.py`; `docs/sbom.cdx.json` con 73 componentes, propiedades del vendor y 6 pruebas.

---

## 8. E6 · Cierre experimental y entrega

- [ ] **T-701 · Matriz experimental definitiva** `AFK` · depende: T-101..T-502, T-705
  - Aceptación: Tablas 4.3–4.6 de la tesis pobladas con resultados reales o `N/E` justificado; H1–H3 con veredicto, IC 95 % y umbral pre-registrado; cero cifras inventadas; aritmética GPU-h con `t_trial` **medido**, no supuesto; K=5 solo como análisis secundario restringido (ver `PLAN.md` §12.5).
  - Evidencia parcial (2026-12-22): familia C1 reevaluada sobre `EXP-C1.1-REAL-TRACE-V2` (ver T-708).
  - Presupuesto medido completo (una época real por condición): C0 273.6 s, AdvTrain 626.5 s, FreeLB 1195.0 s, ADFAR 824.1 s y RobustSAM 872.8 s por época. Etapa 1 (5 condiciones × 10 semillas × fold 0 × 5 épocas) = **52.67 GPU-h de 80** medidos con `scripts/12_gpu_budget.py`; quedan 27.33 para etapa 2. Un trial de FreeLB ronda 100 min: la ejecución exige `--timeout-seconds 7200`.
  - Bloqueo real encontrado y corregido: el trial inyectaba su semilla en `data.seed` y `load_splits` la comparaba con la del manifiesto de splits (42), así que 9 de 10 semillas no cargaban el fold. `data.split_seed` declara ahora la semilla del artefacto de datos (ADR-0027).
  - La matriz ejecuta cadenas por condición (C0 → ataque → C1 → métricas) con compuerta de sanidad y sin escribir trial ni agregados si falla.
  - Tracer bullet real (2026-12-22): un trial C0 con semilla 43 (distinta de la del split) terminó en 22m57s con 0.382 GPU-h y AUC limpia 0.7325; el registro quedó en `EXP-MATRIX-REAL-S1` y el run completo se reanudará con `--resume`. El primer intento destapó que `load_trial_metrics` rechazaba el metadato `split` de `metrics.json` (habría fallado todo trial): corregido con TDD. La diferencia 0.7325 (S43) frente a 0.8189 (S42) justifica las 10 repeticiones.
  - [PENDIENTE: ejecutar la matriz (≈53 h de pared) y poblar Tablas 4.3–4.6]
- [x] **T-702a · Protocolo y formato de la tesis v4.2** `AFK` · depende: nada
  - Aceptación: `Tesis_Darwin-Finch_v4.2_protocolo.docx` con changelog interno (70/15/15 → 80/10/10 agrupado; `Tabla C.1` → `Tabla M.1`; C1 como familia C1.0–C1.3; K=5 secundario), Tabla M.1, matriz maestra de 7 columnas, tabla de 12 vistas arc42, tipografía ITI, 6 palabras clave, Chicago autor-fecha, figuras `N/E`, Anexo F c)/d)/k) en blanco; índices recalculados. Todo hueco de resultado queda en `N/E` o `[PENDIENTE: ...]` justificado.
  - Archivos: tesis v4.2 (binario, fuera de git).
  - Evidencia: `Tesis_Darwin-Finch_v4.2_protocolo.docx` con changelog, Tabla M.1 de 7 columnas, 12 vistas arc42, C1.0–C1.3, 6 palabras clave, Anexo F c)/d)/k) en blanco e índices recalculados. Actualización 2026-12-19: cuerpo a Arial 12 pt e interlineado 1.5 según la guía oficial de titulación del ITI III; referencia GradDiv corregida (Lee, Kim y Lee, 2023, 45(2), 2645–2651, DOI) y reubicada; cita en texto corregida; referencia Yan et al. (2020) añadida; párrafo de datos actualizado a `yan2020-benchmark-2020-11-02`. Cierre 2026-12-22 (formato): las 41 referencias se reconstruyeron en Chicago autor-fecha con cursivas en títulos de revista, libro y actas; las citas en texto pierden la coma antes del año y usan `y` con nombres completos para obras de 2–3 autores (`et al.` desde 4); K=5 pasa a K=4 restringido a C0 y C1.3; 52 entradas de índice corregidas contra el pie de página real del PDF (0 desajustes restantes tras la verificación); validación OOXML superada y renderizado revisado. Copia de seguridad del binario previo: `Tesis_Darwin-Finch_v4.2_protocolo.backup-2026-12-22.docx`.
- [ ] **T-702b · Poblar la tesis v4.2 con resultados** `AFK` · depende: T-701, T-702a
  - Aceptación: cada tabla y figura de resultados poblada con valores medidos o `N/E` justificado; ninguna cifra cambia sin un manifiesto del run que la respalde.
- [ ] **T-703 · Release v0.2.0** `AFK` · depende: T-701, T-702b
  - Aceptación: tag anotado, changelog, model card, hash de artefactos, `pytest` y `ruff` verdes, tesis enlazada.
- [ ] **T-704 · Ensayo de defensa** `HITL` · depende: T-703
  - Aceptación: guion con la matriz de congruencia Objetivo ↔ Hipótesis ↔ DP ↔ Condición ↔ Métrica ↔ Evidencia ↔ Estado; preguntas anticipadas del jurado y respuestas con evidencia del repo.

---

## 9. E7 · Ejecución real (S9)

Corte vertical documentado en `PLAN.md` §12. Sin estas tareas no hay resultados
biológicos: H1–H3 siguen en `N/E`.

- [x] **T-705 · Tracer bullet real (1 semilla, 1 fold, C0 + FGSM)** `HITL` · depende: T-104, T-112
  - Aceptación: run real `EXP-REAL-TRACE` con procedencia verificada, gate de sanidad superado (`clean_auc_c0 >= max(0.55, random_auc + 0.05)`) y `t_trial` medido y registrado; batch máximo estable para 6 GB de VRAM documentado en el YAML; un trial no reproducible se marca, no se promedia.
  - Presupuesto: ≤ 2 GPU-h.
  - Evidencia (2026-12-20): `EXP-REAL-TRACE` entrenó 5 épocas en 22 min 48 s (0.38 GPU-h de pared); test AUC 0.8189 (IC bootstrap no aplica a la fila limpia), mejor val AUC 0.6958; `sanity_passed=true` con umbral 0.6136. `batch_size: 32` documentado en `configs/c0_dnabert2.yaml`. FGSM real `EXP-REAL-TRACE-FGSM` (3m22s) y `EXP-REAL-TRACE-FGSM-BUDGETS` (2m54s) con caché v2, métricas agrupadas (`unit=group`, `n_groups=2`) y 6 filas escritas; total del tracer por debajo de 1 GPU-h. Limitación registrada: accuracy 0.9964 es igual a la clase mayoritaria y el modelo no predijo ningún positivo (0/24); FGSM solo modificó 1 token en 4080/6710 ejemplos y 0 en 2630, por lo que todos los epsilon produjeron el mismo ataque (Delta AUC 0.0386, ASR 0.0 sobre 6686 verdaderos negativos). H1–H3 siguen en `N/E`: esto valida el flujo, no una hipótesis biológica.

- [x] **T-706 · Familia C1 real (C1.0–C1.3) sobre artefactos adversariales de C0** `AFK` · depende: T-705
  - Aceptación: ΔAUC y ASR por variante con IC agrupado (`unit`/`n_groups`); H1/H2 provisionales; C1 no gana AUC limpia por construcción.
  - Presupuesto: ≤ 6 GPU-h.
  - Evidencia parcial (2026-12-20): C1.0 real (`EXP-C1.0-REAL-TRACE`, recuperación 1 época en 6m00s): AUC limpia 0.7807 < C0 0.8189, ΔAUC FGSM 0.0433, AUPRC limpia 0.01041, `sanity_passed=true`. C1.1 real (`EXP-C1.1-REAL-TRACE`, 6m28s, homeóstasis λ=0.1): AUC limpia 0.5212 en métricas (0.5311 en el `metrics.json` del run; los hooks normalizan por batch y el valor depende del orden de evaluación), ΔAUC −0.0672, AUPRC 0.00512, `sanity_passed=false` → excluido de la matriz según `PLAN.md` §12.9. Cobertura FGSM 0.6080 y 0/24 positivos correctos en los tres modelos; H1/H2 siguen en `N/E`. Gasto medido C1.0+C1.1 ≈ 0.21 GPU-h. C1.3 cableado (2026-12-20): ensemble C0+C1.0+C1.1 (`scripts/05 --ensemble`) con AUC limpia 0.6726, ΔAUC −0.0256, AUPRC 0.01181 y acuerdo 1.0 trivial (los tres predicen clase negativa en todo test); `sanity_passed=true` pero el Δ negativo lo arrastra el miembro C1.1 colapsado. C1.2 cableado y medido (2026-12-20): seam `extract_features` con dos adaptadores (pooled del mock reutilizando el tronco del `forward`, y pooler/base HF tolerante a tuplas del código remoto), `selective_tta_batch` por ejemplo y `build_adapted_metrics_records` con detector Mahalanobis ajustado en validación (`scripts/05 --adapt`). Sobre C1.1: AUC 0.5212, ΔAUC −0.0672 (idéntico sin adaptar), OOD limpio 6.74 % / adversarial 4.87 %, temperaturas medias ≈1.0, `sanity_passed=false`: el TTA selectivo no rescata al modelo colapsado. Veredicto provisional con una semilla/fold: ninguna variante C1 mejora a C0 (ni AUC limpia ni ΔAUC), así que H1/H2 quedan **no apoyadas** a escala tracer y siguen `N/E` para la matriz definitiva (T-701).

- [x] **T-707 · Suite sobre el checkpoint real: retirar los dobles de `src/`** `AFK` · depende: T-706
  - Aceptación: ninguna prueba usa un doble de modelo o tokenizer; toda la suite usa el checkpoint fijado con datos sintéticos; ADR-0025 supersede a ADR-0013; CI ejecuta la suite completa; documentación viva congruente.
  - Evidencia (2026-12-21): eliminados `_MockDNABERT`, `use_mock`, `mock_vocab_size`, `mock_hidden_size`, `CharTokenizer` y `ACGTTokenSpace`; `ModelConfig` exige siempre revisión fijada y `TokenSpace` tiene un único adaptador (`HFTokenSpace`). Fixtures de sesión (`model_config`, `real_tokenizer`, `real_token_space`) e instancia real por prueba en `tests/conftest.py`, con siembra para que la cabeza nueva sea reproducible y `gc` tras cada prueba. Configs `*_mock.yaml` → `*_synthetic.yaml`. `test_slow_dnabert2.py` → `test_dnabert2_pipeline.py` sin marcador; `ci.yml` ejecuta la suite completa con caché HF y 60 min. Bugs reales destapados y corregidos: ADFAR con `hidden_states` tensor; flake de la fila de ataque sin aciertos limpios. Suite completa: **439 pruebas**, cobertura **89.10 %**, 10 min 46 s, RSS pico 6.2 GB.

- [x] **T-708 · Semántica de evaluación de la homeóstasis** `AFK` · depende: T-706
  - Aceptación: la evaluación de C1.1 no depende del batch ni del orden; estadísticas congeladas persistidas en el checkpoint; prueba de regresión de invariancia; C1.1-V2 medido y familia C1 reevaluada.
  - Evidencia (2026-12-22): el hook normalizaba con las estadísticas del batch también en evaluación; con los mismos pesos la AUC oscilaba entre 0.5165 y 0.6170 (batch 32/64/8/barajado) frente a 0.7995 sin hooks. Ahora entrena con estadísticas del batch, las acumula en buffers del `state_dict` y evalúa con ellas congeladas (ADR-0026). `EXP-C1.1-REAL-TRACE-V2`: AUC limpia 0.6424 idéntica en `metrics.json` y `metrics_report`, ΔAUC FGSM 0.1223, `sanity_passed=true`; C1.2 sobre V2: 0.6424/0.1222; C1.3 ensemble C0+C1.0+V2: 0.7248/0.0550. Ninguna variante supera a C0 (0.8189/0.0386): H1/H2 sin apoyo a escala tracer y `N/E` para la matriz.

---

## 10. Trazabilidad tesis → código

| Elemento de la tesis | Tareas que lo prueban |
|---|---|
| H1 preservación del rendimiento limpio | T-401, T-403, T-404 |
| H2 superioridad en robustez | T-201–T-204, T-305, T-403 |
| H3 aislabilidad de la contribución | T-205, T-301–T-303, T-403 |
| DP1 poda estructural | Ya implementado (Fase 3) |
| DP2 diversidad sináptica | Ya implementado (Fase 3) |
| DP3 homeóstasis | T-301 |
| DP4 TTA / OOD | T-302 |
| DP5 baselines y ablaciones | T-201–T-205 |
| DP6 umbral H3 y éxito | T-403, T-404 |
| DP7 regulación, privacidad y ledger | T-601–T-604 |
| Split anti-leakage y K=5 | T-102, T-103, T-106 |
| Presupuesto 60–80 GPU-h | T-501, T-502 |

---

## 11. Registro de cambios

| Fecha | Cambio |
|---|---|
| 2026-12-18 | Creación de `TASK.md` con 38 tareas sobre la línea base `ea213f0` (195 pruebas rápidas, `ruff` limpio). |
| 2026-12-18 | Cierre de E0: T-002 (deriva de ARCHITECTURE), T-003 (STATUS), T-004 (ADR-0016), T-005 (CI por SHA + cobertura 88.81 %), T-006 (`evaluation.py`, grafo acíclico). |
| 2026-12-18 | Cierre de T-401: AUPRC, ECE y recall@FPR con 9 pruebas nuevas y definiciones en `CONTEXT.md`. |
| 2026-12-18 | Cierre de T-402: `calibration.py` (temperature scaling en validación, bins de fiabilidad) con 9 pruebas de contrato. |
| 2026-12-18 | Cierre de T-403: `inference.py` (Jarque-Bera, t pareada exacta, Wilcoxon, `d_z`, IC bootstrap, Holm-Bonferroni y umbrales H1-H3) con 19 pruebas. |
| 2026-12-18 | Cierre de T-102: agrupación por homología y cromosoma con holdout a `test`, ADR-0017 y 7 pruebas. |
| 2026-12-18 | Cierre de T-601 y T-604: generador de model card (`docs/MODEL_CARD.md`) y SBOM CycloneDX con 73 componentes (`docs/sbom.cdx.json`), 13 pruebas entre ambos. |
| 2026-12-18 | Cierre de T-103 y T-603: K-fold agrupado con manifiestos y ledger de auditoría encadenado, 22 pruebas entre ambos. |
| 2026-12-18 | Cierre de T-201 y T-404: AdvTrain con `adversarial_input_ids` y runner multi-semilla con presupuesto GPU-h, 18 pruebas entre ambos. |
| 2026-12-18 | Cierre de T-202 y T-405: FreeLB adaptado a tokens L0 con pérdida promediada y figuras reproducibles con esquemas N/E, 13 pruebas entre ambos. |
| 2026-12-18 | Cierre de T-203, T-204 y T-301: ADFAR, Robust SAM y homeóstasis DP3, 11 pruebas entre ambos. |
| 2026-12-18 | Cierre de T-302 y T-303: Mahalanobis OOD, TTA selectiva acotada y ensemble con desacuerdo, 14 pruebas. |
| 2026-12-18 | Cierre de T-205, T-304 y T-305: matriz factorial de ablaciones, ADR-0018 de semántica C1 y ataque discreto con posiciones protegidas, 12 pruebas. |
| 2026-12-18 | Cierre de T-206 y T-501: ADR-0019 de frontera de `attack.py` y contabilidad GPU-h con veredicto de presupuesto, 8 pruebas. |
| 2026-12-18 | Cierre de T-502: `energy.py` con kWh/PUE, CO₂e condicionado al factor oficial y rango de potencia, 8 pruebas. T-104 y T-602 quedan en curso con plantillas y `[PENDIENTE]` justificados; T-701–T-704 siguen bloqueadas por datos reales. |
| 2026-12-18 | Ingesta real de CIRCLE-Seq (Tsai Table 2): `sources.py` con contrato `DatasetSource`, 5549 sitios validados y hash registrado; DPIA firmada por el autor como aceptada. R4 (split real) sigue bloqueada por la clase negativa. |
| 2026-12-18 | Cierre de T-106: `detect_split_leaks` integrado al contrato; 6 pruebas. Se corrigió la agrupación por cromosoma para que solo aplique con holdout explícito (ADR-0017 revisado). |
| 2026-12-19 | T-702 se divide en T-702a (protocolo y formato, sin resultados) y T-702b (poblado). T-701 pasa a depender de T-705 y de una aritmética GPU-h medida. |
| 2026-12-19 | Nueva épica E7 · Ejecución real (S9) con T-705 y T-706; documentada en `PLAN.md` §12. |
| 2026-12-18 | Cierre de T-105: política de negativos derivados (ADR-0020) y primera partición real validada (11098 registros, hash en `DATASET.md`); 8 pruebas. |
| 2026-12-19 | Auditoría de código y documentación. Se corrigieron: H1/H3 incompletos (`auprc_margin`, `ece_margin`, p de Holm), tolerancia vacua (cota de granularidad y rechazo de grupo dominante), manifiestos con `n_unique_guide_seqs`, negativos cableados por CLI a `prepare_splits`, derivación de negativos **por partición** y detección de fugas a nivel target (ADR-0021). Suite: 391 pruebas. |
| 2026-12-19 | Hallazgo abierto: con 11 secuencias de guía únicas el holdout 80/10/10 deja una guía en test, donde `cross_guide` no puede derivar negativos. El protocolo primario debe ser K-fold agrupado sobre el split de desarrollo; la partición real no se regeneró para no fabricar un manifiesto inválido. |
| 2026-12-19 | Protocolo primario decidido: 80/10/10 agrupado por secuencia única de guía (y homología), condicionado a fuente ampliada; K=5 pasa a análisis secundario. Cierre de T-107–T-111: identidad por `guide_seq`, negativos por partición con IDs de contenido, folds con negativos, manifiesto v2 con validación al cargar y modo `--check`. |
| 2026-12-19 | Cierre de T-113: bootstrap agrupado por guía/fold con metadatos `unit`/`n_groups`, ASR `None` sin aciertos limpios, agregación por fold en el runner, congruencia H2/H3 entre criterio y umbral, ADR-0022. 407 pruebas rápidas, cobertura 89.41 %. |
| 2026-12-19 | Datos reales: suplemento NAR 2020 completo (CC BY 4.0) y split primario 12/2/2 escrito con exit 0; contrato multi-ensayo y cuarentena de targets (ADR-0023); K=5 infactible, K=4 máximo. Cierre de T-104 y T-112; T-101 sigue en curso por la cita de versión en la tesis. |
| 2026-12-19 | Deuda de código: caché adversarial v2 con `record_id`/`guide_seq` y bootstrap agrupado en `metrics_report`; `run_matrix` reanudable; `min_holdout_groups` por defecto 2; manifiesto v1 en cuarentena; lane `slow` re-ejecutada (18.46 s). |
| 2026-12-19 | Deuda de seguridad y orquestación: `filelock` 4.2.9 → 4.7.0 (auditoría 41 → 11 avisos, todos de `transformers` 4.x), `requirements.lock` regenerado y lane `slow` verde; `09_run_matrix.py` con validación estricta de matriz, timeout por trial y métricas verificadas contra el manifiesto del run (`load_trial_metrics`). |
| 2026-12-20 | Cierre de T-705 con evidencia medida: C0 real 22 min 48 s, test AUC 0.8189, FGSM real y barrido de presupuestos L0; métricas y tracking escritos. Hallazgo: el modelo no predice positivos y FGSM sobre tokens de una base solo cambia como máximo un token, de modo que todos los epsilon colapsan al mismo ataque; se documenta como límite, no como resultado biológico. |
| 2026-12-20 | Bug corregido con TDD: la fila limpia de métricas incluía `attack_manifest`, por lo que un segundo manifiesto de ataque del mismo run chocaba con `ArtifactCollisionError`; ahora la fila limpia es independiente del ataque y se añadió prueba de dos manifiestos. 435 pruebas rápidas, 1 slow, cobertura 89.38 %; línea base y auditoría verdes. |
| 2026-12-20 | ADR-0024 (cobertura de ataque y transparencia de imbalance) y correcciones TDD: la homeóstasis de C1.1 no se persistía y un C1.1 recargado se comportaba como C1.0 (ahora `plasticity.json` la declara, `provenance` la valida y `load_c1` reaplica los hooks); las filas de métricas declaran `n_positive`, desglose por clase, AUPRC limpia/adversarial y `attack_coverage`. 438 pruebas rápidas, 1 slow, cobertura 89.35 %. |
| 2026-12-20 | T-706 parcial: C1.0 real (AUC 0.7807, ΔAUC 0.0433) y C1.1 real (AUC 0.5212, ΔAUC −0.0672, `sanity_passed=false`, excluido de la matriz) sobre los artefactos FGSM de C0, con tracking regenerado. C1.2/C1.3 quedan `N/E` hasta cablear su evaluación; H1/H2 siguen en `N/E`. |
| 2026-12-20 | C1.3 cableado con TDD y código limpio: `evaluate_ensemble_on_c0_attacks` (fail-closed si los miembros no evaluaron los mismos ejemplos) y `build_ensemble_metrics_records` (un miembro inválido invalida el conjunto), con refactor de `_Member`/`_records_from_evaluations` sin duplicar la verificación; CLI `scripts/05 --ensemble`. Ensemble real C0+C1.0+C1.1: AUC 0.6726, ΔAUC −0.0256, acuerdo 1.0 trivial. 443 pruebas rápidas, 1 slow, cobertura 89.40 %. C1.2 queda como siguiente rebanada (seam de features); H1–H3 siguen en `N/E`. |
| 2026-12-22 | T-702a cerrada: tesis v4.2 en Chicago autor-fecha, cursivas aplicadas en referencias, K=4 restringido y TOC recalculado contra la paginación real; validación OOXML y renderizado revisados. |
| 2026-12-22 | T-708: la homeóstasis congela sus estadísticas en evaluación (ADR-0026); C1.1-V2 reconstruido (AUC 0.6424, ΔAUC 0.1223, sanidad superada), C1.2 y C1.3 reevaluados. Los manifiestos heredados con campos mock retirados siguen cargando (`model_config_from_payload`). T-701 queda como etapa 1 de 50 trials con presupuesto solo medido. |
| 2026-12-21 | T-707: la suite usa el checkpoint real de DNABERT-2 en todas las pruebas (ADR-0025); se retiran el modelo y el tokenizer mock de `src/`, las configs pasan a `*_synthetic.yaml` y CI ejecuta la suite completa. 439 pruebas, cobertura 89.10 %, 10 min 46 s. |
| 2026-12-20 | Cierre de T-706: C1.2 cableado con TDD (seam `extract_features` mock/HF con tuplas del código remoto cubierto en la lane `slow`, `selective_tta_batch` por ejemplo, detector ajustado en validación vía `scripts/05 --adapt`). C1.2 real sobre C1.1 no cambia ΔAUC (−0.0672) ni supera la sanidad. Las cuatro variantes están medidas con IC agrupados; veredicto provisional: ninguna apoya H1/H2 a escala tracer. 449 pruebas rápidas, 1 slow, cobertura 89.25 %. |
| 2026-12-25 | Mantenimiento: `aggregates.json` con `force=True` para reanudar la matriz parcial (T-701); retención de tmp de pytest limitada a fallos (el tmpfs de 7.7 GB se llenaba); 2 avisos nuevos de `uv audit` (`GHSA-p9cj-vqc4-6qf6`, `GHSA-rr9w-vmjp-9cg9`) evaluados y añadidos a la allowlist fechada; deriva documental alineada (scripts 01→15, ADR-0027 aceptado); migración a `transformers` 5.x diferida como T-007 hasta cerrar T-701 por coherencia de `requirements_lock_sha256`. |
