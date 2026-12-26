# STATUS — Darwin-Finch

> Fuente de verdad sobre lo implementado. `ARCHITECTURE.md` describe el sistema
> objetivo; este documento describe el sistema real.
>
> Última actualización: 2026-12-25 (ingesta real de CIRCLE-seq, reanudación de
> la matriz, auditoría fechada, retención de `tmp` en pruebas y deriva
> documental alineada).
>
> **Aviso:** las Fases 0–5 están cerradas. El pipeline sintético corre de
> extremo a extremo con los scripts 01→15 y la suite usa siempre el checkpoint
> real fijado de DNABERT-2, con datos sintéticos y sin lane separada
> (ADR-0025).
>
> La planificación a nivel código vive en `PLAN.md` (estrategia) y `TASK.md`
> (backlog ejecutable).

## Fases

| Fase | Alcance | Estado | Criterio de salida |
|---|---|---|---|
| 0 | Higiene, Git, docs, gates | **Completada** | Historial de commits, ruff limpio, pytest verde, estado honesto |
| 1 | C0: Data + Model + config + runs | **Completada** | `c0_synthetic` corre de extremo a extremo y produce manifiesto verificable |
| 2 | Attack (FGSM/PGD) | **Completada** | Ataques cacheados por procedencia sobre C0 |
| 3 | Plasticity (C1) | **Completada** | C1 con máscaras persistentes, diversidad y evaluación sobre ataques C0 |
| 4 | Metrics + tracking | **Completada** | ASR/Delta AUC nativos y tabla autogenerada con `--check` |
| 5 | Integración y CI | **Completada** | Lock con hashes y CI de la suite completa sobre el checkpoint real |

## Módulos

| Módulo | Fichero | Estado |
|---|---|---|
| Configuración | `src/darwin_ann/config.py` | Implementado: `AppConfig`, `load_config`, herencia `defaults:`, `PlasticityConfig` |
| Reproducibilidad | `src/darwin_ann/reproducibility.py` | Implementado: `set_global_seed`, `seeded_generator`, `seed_worker` |
| Artefactos | `src/darwin_ann/artifacts.py` | Implementado: `write_once` atómico + hashes |
| Runs | `src/darwin_ann/runs.py` | Implementado: `RunManifest` en `results/runs/{exp_id}` |
| Tokenización | `src/darwin_ann/tokenization.py` | Implementado: tokenizer real de DNABERT-2 + `HFTokenSpace` |
| `Data` | `src/darwin_ann/data.py` | Implementado: ingesta, validación con gaps, `plan_splits`/`prepare_splits` y `plan_folds`/`prepare_folds` con grupos por secuencia única de guía (homología y holdout opcionales), negativos por partición, manifiesto v2 validado al cargar, `load_splits`, `build_dataloaders` |
| `Device` | `src/darwin_ann/device.py` | Implementado: resolución de dispositivo y movimiento de batches |
| `Evaluation` | `src/darwin_ann/evaluation.py` | Implementado: `EvalResult` y `evaluate` puros; compartidos por `Model` y `Training` sin ciclo de imports |
| `Model` | `src/darwin_ann/model.py` | Implementado: `build_c0`, `load_c0`, `predict_logits`; reexporta `evaluate`; `finetune_c0` delega |
| `Training` | `src/darwin_ann/training.py` | Implementado: bucle de entrenamiento, checkpoint, artefactos del run, adversarial FGSM/PGD/FreeLB/ADFAR y SAM |
| `Attack` | `src/darwin_ann/attack.py` | Implementado: `AttackContext`, FGSM, PGD, discreto factible, caché y manifiesto de ataques |
| `Plasticity` | `src/darwin_ann/plasticity.py` | Implementado: pruning global, `MaskedLinear`, diversidad, máscaras y homeóstasis opcional con estadísticas congeladas en evaluación (ADR-0026) |
| `C1` | `src/darwin_ann/c1.py` | Implementado: `build_c1_experiment`, `load_c1`, sidecars de procedencia |
| `Provenance` | `src/darwin_ann/provenance.py` | Implementado: verificación fail-closed de runs, ataques y checkpoints C1 |
| `Adversarial eval` | `src/darwin_ann/adversarial_eval.py` | Implementado: C1 evalúa los artefactos C0 sin reatacar |
| `Metrics` | `src/darwin_ann/metrics.py` | Implementado: AUC, AUPRC, ECE, recall@FPR, ASR, Delta AUC, baseline trivial e intervalos bootstrap |
| `Calibration` | `src/darwin_ann/calibration.py` | Implementado: temperature scaling en validación, `ReliabilityBin` y diagrama de fiabilidad |
| `Inference` | `src/darwin_ann/inference.py` | Implementado: Jarque-Bera, t pareada exacta, Wilcoxon, `d_z`, IC bootstrap y Holm-Bonferroni |
| `Ledger` | `src/darwin_ann/ledger.py` | Implementado: cadena de hashes, HMAC de secuencia y verificación fail-closed |
| `Runner` | `src/darwin_ann/runner.py` | Implementado: matriz condición × semilla × fold, ejecución inyectable, agregación con IC y presupuesto GPU-h |
| `Figures` | `src/darwin_ann/figures.py` | Implementado: especificaciones ROC/PR/calibración/ASR/ablaciones/riesgos con estado `N/E` honesto |
| `Adaptation` | `src/darwin_ann/adaptation.py` | Implementado: Mahalanobis OOD y TTA de un paso acotada, selectiva por OOD/confianza |
| `Ensemble` | `src/darwin_ann/ensemble.py` | Implementado: combinación ponderada, desviación entre miembros, acuerdo y entropía |
| `Ablations` | `src/darwin_ann/ablations.py` | Implementado: matriz factorial de 5 condiciones desde una configuración base |
| `Budget` | `src/darwin_ann/budget.py` | Implementado: GPU-h por condición y total, veredicto de presupuesto y factor de reducción |
| `Energy` | `src/darwin_ann/energy.py` | Implementado: kWh con PUE, CO₂e solo con factor de emisión y rango de potencia |
| `Metrics report` | `src/darwin_ann/metrics_report.py` | Implementado: validación de hashes/generador y registros `results/metrics` |
| `Tracking` | `src/darwin_ann/tracking.py` | Implementado: tabla entre marcadores y `--check` |
| `Model card` | `src/darwin_ann/model_card.py` | Implementado: render determinista desde el manifiesto, con `N/E` y sin afirmar conformidad |
| `SBOM` | `src/darwin_ann/sbom.py` | Implementado: CycloneDX 1.5, inventario de licencias y componente vendorizado |
| `Sources` | `src/darwin_ann/sources.py` | Implementado: adaptador CIRCLE-Seq, política de negativos derivados y dataset etiquetado (ADR-0020) |
| Orquestación | `scripts/01`–`scripts/15` | Implementado para datos, C0, C1, ataques, métricas, tracking, model card, SBOM, matriz, figuras, ablaciones, presupuesto GPU, energía, auditoría de dependencias e ingesta CIRCLE-Seq |

## Decisiones tomadas (2026-11-01)

| ID | Decisión | Registro |
|---|---|---|
| D1 | Split 80/10/10 por registros, guías disjuntas, estratificado por `label`, tolerancia ±3 pp (ampliada por granularidad cuando hay pocas guías) | ADR-0008 |
| D2 | Bulges representados con `-` en secuencias alineadas | ADR-0006 |
| D3 | `prepare_splits()` escribe; `build_dataloaders()` es puro | ADR-0008 |
| D4 | `results/runs/{exp_id}` para manifiestos; `models/` solo para pesos | ADR-0009 |
| D5 | Tokenizer inyectado en `build_dataloaders`; el espacio ACGT se encapsula en `tokenization.py` | ADR-0010 |
| D6 | Lock: `uv.lock` es la resolución autoritativa; `requirements.lock` es un export con hashes | ADR-0013 |
| D7 | `skills-main/` fuera del repo (ignorado en `.gitignore`) | `.gitignore` |
| D8 | FGSM/PGD nativos sobre `TokenSpace`; no se usa GenoArmory para PGD | ADR-0010 |
| D9 | C1 carga C0, poda capas 1–11, persiste máscaras y distribución determinista | ADR-0001/0003/0004 |
| D10 | La caché adversarial pertenece al generador C0; C1 consume `adv_input_ids` | ADR-0011 |
| D11 | Métricas nativas puras; JSON es la fuente de verdad; MLflow fuera del camino crítico | ADR-0012 |
| D12 | Cadena de suministro: `revision` fijada obligatoria, lock con hashes, auditoría contra allowlist fechada y Dependabot | ADR-0014 |
| D13 | ASR y Delta AUC publican intervalos bootstrap deterministas; no alteran la validez de procedencia | ADR-0015 |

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

## Contratos verificados en Fase 2

- `TokenSpace` expone `identity`, `candidate_ids`, `pad_token_id`,
  `is_special` y `decode`; `HFTokenSpace` es el único adaptador (ADR-0010).
- Solo se sustituyen posiciones con `attention_mask=1` y token candidato; los
  especiales y los gaps nunca cambian.
- `epsilon` es L0: `k = max(1, floor(epsilon * L_eligible))`, o `0` si
  `epsilon=0`.
- FGSM es un paso; PGD itera y proyecta a la bola L0. PGD con una iteración
  coincide con FGSM.
- Los ataques se ejecutan solo sobre `test`; `AttackContext` rechaza otros
  splits.
- La caché es write-once, atómica y con sidecar de hash. Un `.pt` huérfano o
  alterado falla explícitamente.
- `cache_key` cubre modelo, split, token space, `max_length`, ataque, epsilon,
  iteraciones y semilla; `exp_id` queda fuera para permitir reutilización.
- Los payloads cacheados excluyen `runtime_s`, de modo que reejecutar una clave
  existente no provoca colisión.
- `scripts/04` escribe `results/adversarial/attack_runs/{exp_id}.json` con el
  generador y la matriz de ataques; C1 se evalúa sobre esos mismos ejemplos.

## Contratos verificados en Fase 3

- La poda es global por magnitud y ceroa exactamente `floor(sparsity * N)`
  pesos elegibles; las máscaras son booleanas y persistentes.
- Solo se podan las capas 1–11 del encoder; embeddings, LayerNorm, bias y
  cabeza quedan intactos. C0 nunca se muta.
- `MaskedLinear` aplica `weight * mask` en el forward; recovery no puede
  despodar.
- La diversidad usa un `torch.Generator` local sembrado: mismo seed, mismas
  máscaras y pesos; la máscara efectiva es `pruning ∩ diversity`.
- `models/c1/{exp_id}` contiene pesos, `pruning_masks.pt`,
  `diversity_masks.pt` y `plasticity.json`; `load_c1` reconstruye las máscaras
  antes de cargar el state dict.
- `load_c1` falla cerrado: exige `plasticity.json`, verifica los hashes de
  ambas máscaras, comprueba que diversidad sea subconjunto de pruning y que la
  fuente C0 coincida con el manifiesto cuando se le pasa el hash esperado.
- El manifiesto del run incluye `source_exp_id`, `recovery_epochs` y el hash
  del directorio de pesos.

## Contratos verificados en Fase 4

- `compute_attack_metrics` restringe ASR a los aciertos limpios y publica
  `n_clean_correct`, `n_total`, `Adv AUC` y `Delta AUC`.
- El baseline trivial es determinista por seed y se registra como diagnóstico
  (`sanity_passed`). El umbral es `max(0.55, random_auc + 0.05)` y el margen se
  publica como `sanity_margin`; un run por debajo conserva métricas correctas y
  no altera `valid` ni `status`.
- Un fallo de procedencia (pesos cambiados, generador, fuente o split distinto,
  run no exitoso, sidecar C1 inválido) produce `valid=false`, `Pendiente`,
  ASR/Delta `null` y ningún JSON parcial.
- El reporte cruza `source_exp_id` y `split_hash` del manifiesto de ataques
  contra el run evaluado; un ataque de otro experimento o split no publica
  métricas.
- C0 y C1 escriben registros en `results/metrics/{exp_id}.json`; los IDs de
  ataque incluyen el experimento del modelo para no colisionar.
- ASR y Delta AUC incluyen un objeto `uncertainty` con intervalos percentiles
  al 95% (1000 remuestreos, semilla del run). Las filas limpias e inválidas lo
  dejan en `null`; la incertidumbre no cambia `valid` ni `status`.
- `scripts/06` solo toca el bloque entre marcadores y `--check` falla si la
  tabla está desactualizada.

## Contratos verificados en Fase 5

- `pyproject.toml` declara las dependencias directas con versión exacta;
  `uv.lock` resuelve transitivas y `requirements.lock` se exporta con hashes.
- `tests/test_packaging.py` falla si el lock pierde hashes o vuelve una
  dependencia muerta.
- CI ejecuta `ruff check`, `ruff format --check` y la suite completa con
  `uv sync --frozen` y caché de HuggingFace; ya no hay lane `slow` separada
  (ADR-0025).
- `tests/test_dnabert2_pipeline.py` entrena un batch real, ejecuta FGSM/PGD,
  construye C1, recarga y calcula métricas dentro de la suite normal.
- El modelo real necesita `einops` (lo importa su código remoto) y usa siempre
  la rama de atención PyTorch, no el kernel Triton.
- `load_c0` reconstruye la arquitectura desde el `model_id` fijado y carga el
  `pytorch_model.bin` local; el checkpoint propio no contiene el código remoto.
- `ModelConfig` exige una revisión de 40 caracteres hexadecimales; ramas y
  etiquetas flotantes se rechazan siempre.
- `datasets` se eliminó del conjunto directo: no lo usa el pipeline nativo y
  arrastraba 16 transitivas. `fsspec` permanece por `huggingface-hub` y se fijó
  en `2026.9.0`.
- CI declara `permissions: contents: read`, no persiste credenciales y ejecuta
  la auditoría contra `security/audit-allowlist.json` (bloqueante); Dependabot
  cubre `uv` y Actions.
- `SECURITY.md` documenta el modelo de amenazas y el riesgo aceptado de
  `transformers` 4.x mientras el pipeline real siga verde.

## Mantenimiento 2026-12-18

- `evaluation.py` se extrajo de `model.py` (`EvalResult`, `evaluate`) para que
  `training.py` no dependa de `model.py`. El grafo de imports de
  `src/darwin_ann/` queda acíclico a nivel de módulo; `model.finetune_c0`
  conserva una importación diferida de `training` para no cargar todo el
  pipeline al importar el paquete.
- `model.py` reexporta `EvalResult` y `evaluate`: la API pública
  (`darwin_ann.EvalResult`, `darwin_ann.evaluate`) no cambia.
- Verificación de la línea base (2026-12-19): 419 pruebas rápidas pasaron (1
  deseleccionada) y la lane `slow` de DNABERT-2 pasó en 18.46 s.
- T-113: `metrics.bootstrap_attack_intervals` admite grupos (bootstrap de
  clúster) y declara `unit`/`n_groups`; ASR sin aciertos limpios es `None`;
  `runner.aggregate_records` agrega por fold; H2/H3 quedaron congruentes con su
  criterio (ADR-0022). `metrics_report` sigue en bootstrap por registro hasta
  que la caché adversarial transporte identificadores de registro.
- La lane `slow` de DNABERT-2 se re-ejecutó el 2026-12-19 tras los cambios de
  identidad de registros: 1 test pasado en 18.46 s. El registro del 2026-11-08
  (58 s) queda como histórico, no como estado vigente.
- `PLAN.md` y `TASK.md` documentan la estrategia y el backlog ejecutable.
- `calibration.py` añade temperature scaling ajustado en validación y bins de
  fiabilidad, con 9 pruebas de contrato; la evaluación de calibración se hace
  en test, nunca en el split de ajuste.

## Mantenimiento 2026-12-19 (datos reales y deuda)

- **Contrato multi-ensayo (ADR-0023).** `source_assay` es procedencia declarada,
  no una constante. El benchmark NAR 2020 (Yan et al.) se ingesta como
  `Yan2020-benchmark`; Tsai queda como validación cruzada. Suplemento
  completo: 37 715 424 bytes, SHA-256 `a25e959b…f1e`, CC BY 4.0.
- **Split primario real.** 12/2/2 grupos (54 317/6 848/6 710 registros), ambas
  clases por partición, `min_holdout_groups=2`, tolerancia por granularidad
  0.187, sin fugas de `guide_seq` ni de targets a identidad 0.9. Manifiesto v2
  con `realized_ratio` 360.04 registrado. `--check` devuelve `exit 0`.
- **K=5 infactible** con 16 grupos y `min_holdout_groups=2`; K=4 es el mayor
  K válido. No se relaja el gate.
- **Cuarentena determinista de targets** (ADR-0023): 131 pares entre guías,
  161 targets y 195 registros retirados antes del split; manifiesto en
  `data/raw/nar2020/target_quarantine.json`.
- **Caché adversarial v2.** El payload transporta `record_id` y `guide_seq`;
  una caché antigua o sin identidad se rechaza en vez de agrupar por registro.
  `metrics_report` pasa `groups=` y publica `unit`/`n_groups`.
- **`run_matrix` reanudable.** Con `resume=True` valida los trials escritos, los
  reutiliza y suma sus GPU-h al presupuesto; sin `resume` un trial existente
  aborta antes de gastar cómputo.
- **`min_holdout_groups` por defecto 2.** Una configuración accidental ya no
  acepta una sola guía en `val`/`test`.
- **Manifiesto legado v1 en cuarentena** (`data/legacy/splits-schema-v1-20261218`),
  sin referencias activas.

La deuda heredada del análisis inicial está resuelta y su historial de cierre
vive en `TASK.md`; aquí no se repite.

## Mantenimiento 2026-12-20 (T-705 y corroboración)

- **Línea base P0 (2026-12-20):** `ruff check` y `ruff format --check` sin
  errores; `14_audit_deps.py` con 6 avisos permitidos y exit 0;
  `01_prepare_data.py --check` con exit 0; 435 pruebas rápidas con cobertura
  89.38 %; lane `slow` con 1 prueba en 37.54 s.
- **Flujo de datos real P1:** split 54 317/6 848/6 710 registros, positivos
  146/18/24, ambas clases por partición, grupos de `guide_seq` disjuntos y
  `detect_split_leaks(target_identity=0.9)` vacío. Cuarentena con 161 targets;
  ningún archivo de `data/`, `models/`, `results/`, `skills-main/` o `.docx`
  está versionado.
- **C0 real (`EXP-REAL-TRACE`)**: 5 épocas en 22 min 48 s (0.38 GPU-h de
  pared); test AUC 0.8189, mejor val AUC 0.6958, accuracy 0.9964 igual a la
  clase mayoritaria (prevalencia positiva 0.358 %, 24/6710). Gate de sanidad
  superado: umbral 0.6136, margen 0.2053. Hashes de pesos, datos y split
  verificados contra el manifiesto.
- **FGSM real y corroboración P2:** `EXP-REAL-TRACE-FGSM` con epsilon
  0.01/0.05/0.10 y `EXP-REAL-TRACE-FGSM-BUDGETS` con 0.2/0.3/0.5. Todas las
  filas tienen adv AUC 0.7803, Delta AUC 0.0386, ASR 0.0 y bootstrap agrupado
  `unit=group`, `n_groups=2` (Delta AUC IC 95 % [0.0231, 0.3136]). AUC
  recalculado de forma independiente con `sklearn` desde las cachés coincide
  salvo redondeo en el sexto decimal (0.818866 vs 0.818869 y 0.780268 vs
  0.780265).
- **Límites del resultado (no es evidencia biológica):** el modelo predijo
  0 positivos en test (0/24); el denominador de ASR son los 6686 verdaderos
  negativos correctos, no los positivos. Con la tokenización de DNABERT-2 solo
  son elegibles tokens de una base: 4080/6710 ejemplos tienen una posición
  elegible y 2630 ninguna, por lo que todos los epsilon producidos modifican
  como máximo un token y generan tensores adversariales idénticos. H1–H3
  permanecen en `N/E`.
- **Bug corregido con TDD:** la fila limpia de `metrics_report` incluía
  `attack_manifest`; un segundo manifiesto de ataque del mismo run chocaba en
  `write_once` con `ArtifactCollisionError`. La fila limpia ahora no referencia
  un ataque concreto (`attack_manifest: null`) y hay prueba de dos manifiestos;
  los artefactos previos se conservaron en
  `results/legacy/metrics-before-clean-row-fix-20261220` (ignorado).
- **Tracking:** `ARCHITECTURE.md` regenerado y `06_update_tracking.py --check`
  en exit 0 con 1 fila limpia y 6 filas FGSM.

## Mantenimiento 2026-12-20 (T-706 parcial: C1.0/C1.1 reales)

- **Decisiones ADR-0024.** El espacio de tokens se mantiene de una sola base
  (ADR-0010); cada fila FGSM declara `attack_coverage` (en los runs reales,
  4,080/6,710 ejemplos modificados, fracción 0.6080) y cada fila de métricas
  declara `n_positive`, aciertos limpios por clase y AUPRC limpia/adversarial.
  Sin ajuste de umbral en test y sin cambiar el gate de sanidad pre-registrado.
- **Bug de persistencia corregido (TDD).** La homeóstasis no se escribía en
  `plasticity.json` y `load_c1` no reaplicaba los hooks: un C1.1 recargado se
  comportaba como C1.0. Ahora el sidecar declara `homeostasis`, coeficiente y
  objetivos, `provenance` los valida fail-closed (`invalid_c1_sidecar`) y
  `load_c1` reaplica `apply_homeostasis`. Los sidecars legados sin los campos
  cargan como `homeostasis=False`. Suite: 438 rápidas + 1 slow, cobertura
  89.35 %, auditoría con exit 0.
- **C1.0 real** (`EXP-C1.0-REAL-TRACE`, poda 30 % + diversidad, recuperación
  1 época en 6m00s): AUC limpia de test **0.7807** < C0 0.8189 (no gana AUC
  limpia, por construcción), FGSM ΔAUC **0.0433**, AUPRC limpia **0.01041**
  (prevalencia 0.00358), `sanity_passed=true`, IC agrupados `n_groups=2`.
- **C1.1 real** (`EXP-C1.1-REAL-TRACE`, + homeóstasis λ=0.1, 6m28s): AUC
  limpia **0.5212** en `metrics_report` (0.5311 en el `metrics.json` del run;
  los hooks normalizan estadísticas por batch, así que el valor depende del
  orden/composición del lote), FGSM ΔAUC **−0.0672**, AUPRC **0.00512**,
  `sanity_passed=false`. Queda **excluido de la matriz** según `PLAN.md`
  §12.9; sus filas son evidencia del fallo, no un resultado de robustez.
- **Lectura honesta.** Los tres modelos predijeron correctamente **0/24**
  positivos: ASR 0.0 se refiere a verdaderos negativos y ΔAUC describe un
  ataque de un token sobre el 60.8 % del split. H1/H2 siguen en `N/E`.
- **Pendiente en T-706:** `adaptation.py` (TTA/OOD) y `ensemble.py` son módulos
  puros sin consumidor en `metrics_report`; C1.2 y C1.3 quedan `N/E` hasta
  cablear su evaluación (siguiente rebanada). SAM sigue sin medirse.
- **Artefactos:** las métricas previas se conservaron en
  `results/legacy/metrics-v1-20261220` (ignorado); el directorio vigente trae
  12 filas (3 modelos × limpia + 3 ε) y el tracking regenerado pasa `--check`.

## Mantenimiento 2026-12-20 (T-706: ensemble C1.3 cableado)

- **`adversarial_eval.evaluate_ensemble_on_c0_attacks`** combina logits de
  ≥2 miembros con `ensemble.combine_ensemble` solo si todos evaluaron
  exactamente los mismos ejemplos (etiquetas, `cache_key`, identidad de
  registro/guía e `input_ids`); en caso contrario falla cerrado. Devuelve
  `EnsembleAttackEvaluation` (subclase de `AttackEvaluation`) con acuerdo y
  desviación media de probabilidades por pasada limpia/adversarial.
- **`metrics_report.build_ensemble_metrics_records`** reutiliza la
  verificación por miembro (`_Member`, `_read_member`,
  `_records_from_evaluations`) sin duplicar lógica: un miembro con problemas
  de procedencia invalida el ensemble completo con registros `valid=false`.
  `scripts/05` acepta `--run` repetidas con `--ensemble` y conserva el modo
  de un solo run. Suite: **443 rápidas + 1 slow**, cobertura **89.40 %**,
  `ruff` limpio, tracking con `--check` en exit 0.
- **Ensemble real C0+C1.0+C1.1** (miembros declarados, sin selección posterior):
  AUC limpia **0.6726**, FGSM ΔAUC **−0.0256**, AUPRC **0.01181**,
  `sanity_passed=true`, acuerdo **1.0 trivial** — los tres miembros predicen
  la clase negativa en los 6,710 ejemplos, así que no hay desacuerdo que
  medir. El Δ negativo lo arrastra el miembro C1.1, cuyo colapso ya estaba
  registrado; el ensemble no rescata a C1.1 ni lo oculta.
- **Pendiente en T-706:** C1.2 (TTA/OOD). Cablearlo exige primero un seam de
  extracción de features en `model.py` con dos adaptadores (pooled del mock y
  pooler de HF) y ajustar `MahalanobisDetector` sobre features de validación
  (nunca de test); es la siguiente rebanada. `adaptation.py` sigue siendo un
  módulo puro probado, sin consumidor en el pipeline. H1–H3 continúan `N/E`.

## Mantenimiento 2026-12-20 (T-706 cerrada: C1.2 cableado y medido)

- **Seam de features (`model.extract_features`).** Dos adaptadores reales:
  el mock expone `pooled_features` (su `forward` lo reutiliza; sin duplicar el
  tronco) y los clasificadores HF usan el pooler de su modelo base o la media
  enmascarada del último estado oculto. El código remoto de DNABERT-2 devuelve
  tuplas planas, no `ModelOutput`: el adaptador acepta ambas formas (prueba
  unitaria con base falsa y aserción en la lane `slow` real). `predict_logits`
  y `extract_features` comparten `_eval_batches` (eval + no-grad + lotes).
- **`adaptation.selective_tta_batch`.** Una temperatura acotada por ejemplo
  con un paso de entropía vectorizado por fila; las filas no activadas quedan
  byte a byte intactas con T=1.0. La validación de parámetros se comparte con
  `one_step_tta` (`_validate_tta_params`).
- **`metrics_report.build_adapted_metrics_records` + `scripts/05 --adapt`.**
  Ajusta `MahalanobisDetector` sobre features de **validación** (loader de
  referencia inyectable o el declarado en `config.data` del manifiesto; nunca
  test) y evalúa con `evaluate_adapted_on_c0_attacks`. Las filas declaran
  fracciones OOD/activadas y temperaturas medias. Suite: **449 rápidas + 1
  slow**, cobertura **89.25 %**, tracking `--check` en exit 0.
- **C1.2 real sobre C1.1** (3m03s): AUC 0.5212, ΔAUC **−0.0672** idéntico al
  C1.1 sin adaptar, OOD limpio 6.74 % / adversarial 4.87 %, temperaturas
  medias ≈1.0, `sanity_passed=false`. El TTA selectivo no rescata al modelo
  colapsado; se reporta tal cual.
- **Cierre de T-706.** Las cuatro variantes (C1.0, C1.1, C1.2, C1.3-ensemble)
  están medidas sobre los artefactos FGSM de C0 con IC agrupados
  (`n_groups=2`). Veredicto provisional con una semilla/fold: ninguna mejora
  a C0 ni en AUC limpia ni en ΔAUC, así que H1/H2 quedan **no apoyadas** a
  escala tracer y continúan `N/E` para la matriz definitiva (T-701). SAM
  sigue sin medirse.

## Mantenimiento 2026-12-21 (T-707: suite sobre el checkpoint real)

- **Sin dobles de modelo ni tokenizer.** Se eliminan `_MockDNABERT`,
  `use_mock`, `mock_vocab_size`, `mock_hidden_size`, `CharTokenizer` y
  `ACGTTokenSpace`; `ModelConfig` exige siempre una revisión fijada de 40 hex y
  `TokenSpace` tiene un único adaptador, `HFTokenSpace` (ADR-0025, que
  supersede a ADR-0013).
- **Fixtures reales.** `tests/conftest.py` comparte `model_config`,
  `real_tokenizer` y `real_token_space` por sesión; cada prueba construye un
  modelo nuevo desde la caché (≈0.2 s, sin estado mutable compartido) y
  `real_model` siembra torch para que la cabeza recién inicializada sea
  reproducible. Un `gc` automático tras cada prueba evita apilar modelos de
  117 M parámetros (en C1 el pico bajó de 9.2 GB a 5.4 GB).
- **Solo CPU por contrato.** `conftest.py` deja `CUDA_VISIBLE_DEVICES` vacío
  salvo override explícito: la suite debe comportarse como el runner de CI sin
  GPU y no competir por la GPU local de 6 GB.
- **Configs sintéticas.** `*_mock.yaml` → `*_synthetic.yaml` con modelo real y
  `max_length: 32`; ataques y e2e actualizados. `docs/CONTEXT.md` define «dato
  sintético» como el único doble admitido.
- **Bugs reales corregidos.** ADFAR hacía `if hidden_states:` sobre un tensor
  (el código remoto de DNABERT-2 devuelve un tensor, no una tupla); la fila de
  ataque podía quedar inválida al azar cuando la cabeza sin sembrar no acertaba
  ningún ejemplo limpio.
- **Verificación.** Suite completa: **439 pruebas**, cobertura **89.10 %**,
  10 min 46 s, RSS pico 6.2 GB (16 hilos CPU). Para C1, ejecutar con `TMPDIR`
  en disco real: los checkpoints de prueba agotan un tmpfs pequeño.
- CI ejecuta la suite completa con caché de HuggingFace y timeout de 60 min;
  se retira el workflow `slow` y el marcador homónimo.

## Mantenimiento 2026-12-22 (T-708: homeóstasis determinista)

- **Bug diagnosticado (`diagnose`).** Los hooks de homeóstasis normalizaban cada
  salida de LayerNorm con la media y varianza del batch actual también en
  evaluación. Con los pesos de `EXP-C1.1-REAL-TRACE`, la AUC de test limpia era
  0.5311 en batch 32, 0.5212 en 64, 0.5165 en 8 y 0.6170 con el cargador
  barajado; los mismos pesos sin hooks son estables en 0.7995 (Δlogit máximo
  5e-6). Las métricas publicadas de C1.1 dependían del orden de evaluación.
- **Arreglo (TDD, ADR-0026).** En entrenamiento el hook mantiene el
  comportamiento (estadísticas del batch) y acumula estadísticas de ejecución en
  buffers registrados (`_homeostasis_mean_{i}`, `_homeostasis_variance_{i}`,
  `_homeostasis_count_{i}`) con la fórmula paralela de media/varianza. En
  evaluación usa esas estadísticas congeladas. Los buffers forman parte del
  `state_dict`, así que viajan en `pytorch_model.bin` y quedan cubiertos por el
  hash de pesos; `load_c1` aplica los hooks antes de cargar y un checkpoint sin
  buffers falla cerrado. Pruebas nuevas: invariancia de logits al batch
  (`atol=1e-5`), actualización solo en modo entrenamiento y roundtrip del estado.
- **C1.1-V2 (`EXP-C1.1-REAL-TRACE-V2`, 6m32s, RSS 5.5 GB).** AUC limpia
  0.6424, idéntica en `metrics.json` y `metrics_report` (antes discrepaban),
  ΔAUC FGSM 0.1223 con `adv_auc` 0.5201, `sanity_passed=true` (umbral 0.55).
  C1.2 sobre V2: 0.6424/0.1222 (TTA selectivo sin efecto). C1.3 ensemble
  C0+C1.0+V2: 0.7248/0.0550. Ninguna variante supera a C0 (0.8189/0.0386):
  H1/H2 siguen sin apoyo a escala tracer y `N/E` para la matriz. El artifact
  anterior se conserva como evidencia histórica y no debe citarse.
- **Eje de estadísticas comparado.** Con los mismos pesos: per-example 0.4084,
  per-position 0.3855/0.4859, per-hidden 0.4245 y batch+seq 0.4910/0.4718 frente
  a 0.7995 sin hooks. La renormalización post-afín daña al clasificador, no el
  eje elegido; se documenta como resultado negativo de DP3 en inferencia.
- **Verificación.** Suite completa: **444 pruebas**, cobertura **88.86 %**,
  14 min 23 s, RSS pico 6.3 GB, `ruff check` y `ruff format --check` limpios;
  tracking `--check` en exit 0.
- **SAM medido (`EXP-SAM-TIMING`).** Una época completa sin AMP: 14m32.76s de
  pared (872.8 s/época, 3.2× C0), RSS 3.3 GB, AUC limpia 0.6721 y val AUC
  0.4664 (el preflight no es una celda de matriz). El presupuesto medido
  C0 + RobustSAM para 10 semillas × fold 0 suma 15.92 GPU-h de 80, con
  AdvTrain/FreeLB/ADFAR aún por medir.
- **Manifiestos heredados.** `metrics_report` reconstruía `ModelConfig(**payload)`
  desde el manifiesto; los runs anteriores a ADR-0025 aún declaran `use_mock`,
  `mock_vocab_size` y `mock_hidden_size`, y fallaban con `TypeError`.
  `config.model` ahora se interpreta con `model_config_from_payload`, que ignora
  solo esos campos retirados y rechaza cualquier otro desconocido (prueba de
  contrato). El ensemble C1.3 pudo volver a ejecutarse.

## Mantenimiento 2026-12-22 (T-702a: tesis v4.2 en Chicago)

- **Formato.** Las 41 referencias se reconstruyeron en Chicago autor-fecha
  (autor. año. "título". *revista* vol (núm): páginas. DOI) con cursivas en
  títulos de revista, libro y actas; las citas en texto pierden la coma antes
  del año y usan `y` con nombres completos para 2–3 autores (`et al.` desde 4).
  La lista conserva el orden alfabético (Lee antes de Listgarten) y la entrada
  OECD se alinea con su cita en texto.
- **K=5 → K=4.** La validación cruzada secundaria queda restringida a C0 y C1.3
  con K=4 por la infactibilidad de K mayor con los grupos disponibles.
- **Índices.** El TOC es texto plano y ya estaba desfasado 1–2 páginas antes de
  esta revisión; se corrigieron 52 entradas contra el número impreso en el pie
  de cada página del PDF y una segunda pasada confirma 0 desajustes.
- **Verificación.** Validación OOXML superada (1381 → 1382 párrafos), PDF de 63
  páginas y revisión visual de la página de referencias y de una página con
  citas. Copia de seguridad del binario previo:
  `Tesis_Darwin-Finch_v4.2_protocolo.backup-2026-12-22.docx`.

## Mantenimiento 2026-12-22 (T-701: cadena por trial y presupuesto medido)

- **Bloqueo real (`diagnose`).** La matriz pre-registra 10 semillas (42-51),
  pero el payload del trial inyectaba la semilla del trial en `data.seed` y
  `load_splits` la comparaba con la del manifiesto de splits (42): 9 de 10
  semillas fallaban con "Los splits se generaron con seed=42 y la config usa
  seed=43". Regenerar el split por semilla rompería la comparación pareada.
  `DataConfig.split_seed` declara la semilla del artefacto de datos y
  `load_splits` la usa cuando está presente; `trial_config_payload` la conserva
  en cada paso del trial (ADR-0027, propuesto). Verificado con el fold real:
  las semillas 42, 43 y 51 cargan 54317/6848/6710 filas.
- **Cadena por trial (`tdd`).** Una condición de la matriz puede ser una ruta o
  `{train, c1, attack}`: `ConditionPlan` valida que `c1` y `attack` se declaren
  juntos y que los directorios de pesos encadenen; `trial_pipeline_payloads`
  deriva los tres configs con el sufijo del trial y el ataque apuntando al C0
  del trial; `select_trial_metrics` exige el gate de sanidad del registro
  limpio y un único registro válido por epsilon; `normalize_run_metrics`
  unifica `auc` con `clean_auc`. `09_run_matrix.py` ejecuta 02 → 04 → 03 → 05
  para las condiciones con cadena y no escribe trial ni agregados si la
  sanidad falla (e2e con el pipeline sintético).
- **Tracer bullet real.** Un trial C0 con semilla 43 (distinta de la del
  split) terminó en 22m57s con 0.382 GPU-h y AUC limpia 0.7325; su registro
  quedó en `EXP-MATRIX-REAL-S1` para reanudar el run completo con `--resume`.
  El primer intento falló tras 22m47s porque `load_trial_metrics` rechazaba el
  metadato `split` de `metrics.json`, lo que habría hecho fallar todos los
  trials de la matriz; se corrigió con TDD (`_RUN_METADATA_KEYS`) y sigue
  rechazando métricas no numéricas. La semilla 43 (0.7325) frente a la 42
  (0.8189) muestra la variación entre semillas que justifica las 10
  repeticiones pre-registradas.
- **Presupuesto medido.** Una época real por condición: C0 273.6 s,
  AdvTrain 626.5 s, FreeLB 1195.0 s, ADFAR 824.1 s y RobustSAM 872.8 s. La
  etapa 1 (50 trials × 5 épocas) cuesta **52.67 GPU-h de 80** y deja 27.33 para
  etapa 2; un trial de FreeLB ronda 100 min, así que exige
  `--timeout-seconds 7200`.
- **Verificación.** Suite completa: **454 pruebas**, cobertura **89.21 %**,
  12 min 04 s, RSS pico 6.2 GB, `ruff check` y `ruff format --check` limpios;
  tracking `--check` en exit 0.

## Mantenimiento 2026-12-24 (ingesta real de CIRCLE-seq, GSE228569)

- **Fuentes verificadas.** Se documentan dos fuentes abiertas de CRISPR
  CIRCLE-seq (Tsai 2017, `10.1038/nmeth.4278` / SRA `SRP103697` / `tsailabSJ/circleseq`;
  y GEO `GSE228569`, PMID 37400614), separándolas explícitamente de los datasets
  *Circle-seq* de eccDNA, que no son datos off-target de Cas9.
- **Adaptador de pipeline (`tdd`).** `CircleSeqPipelineSource` +
  `normalize_circle_seq_pipeline` normalizan la salida real
  `*_identified_matched.txt` del pipeline de Tsai a `REQUIRED_COLUMNS` y delegan
  la validación en `validate_circle_seq`: recorte del PAM de 2 nt, preferencia de
  alineaciones con *gaps*, conservación de *bulges* DNA/RNA, recálculo de
  `mismatches`, IDs deterministas y colapso de duplicados `(guide_seq, target_seq)`.
- **Orquestación fina.** `scripts/15_ingest_circle_seq.py` escribe un Parquet
  canónico y un manifiesto write-once con SHA-256 de entrada/salida, recuentos,
  `labels`, `bulge_types` y `split_ready`; no inventa splits ni negativos.
- **Datos reales.** El fichero `GSM7124235_CIRCLEseq_175_identified_matched.txt.gz`
  se descargó a `data/raw/circle_seq_gse228569/` (ignorado por git) y se ingestó:
  683 filas → 670 pares únicos, `n_unique_guide_seqs=1`, `labels={1: 670}`,
  `bulge_types={DNA: 146, RNA: 60, none: 464}`, `split_ready=false`. No sirve
  para validación de generalización ni para `cross_guide`; el dataset primario
  multi-guía sigue siendo NAR 2020 (ADR-0028).
- **Verificación.** `tests/test_sources.py` y `tests/test_ingest_circle_seq_script.py`:
  30 pruebas en verde; `ruff check .` y `ruff format --check .` limpios.

## Mantenimiento 2026-12-25 (reanudación de matriz, auditoría y deriva documental)

- **Reanudación de la matriz (T-701).** `run_matrix` escribía
  `aggregates.json` con `write_once_json` sin `force`: un run interrumpido no
  podía regenerar los agregados porque el fichero ya existía
  (`ArtifactCollisionError`). Se añade `force=True` solo para
  `aggregates.json`; los `trials/*.json` individuales siguen write-once.
  `uv run python scripts/09_run_matrix.py --execute --resume` vuelve a ser
  usable sobre `results/matrix/EXP-MATRIX-REAL-S1/` (14 trials ya escritos).
- **Retención de tmp de pytest.** `pyproject.toml` fija
  `tmp_path_retention_policy = "failed"` y `tmp_path_retention_count = 1`:
  `/tmp` es un tmpfs de 7.7 GB y conservar 3 ejecuciones de ~2.5 GB (checkpoints
  reales de DNABERT-2) lo llenaba a mitad de suite y provocaba `OSError:
  [Errno 122]` en masa. La suite local completa usa
  `--basetemp=$PWD/.venv/pytest-tmp` para no depender del tmpfs.
- **Deriva de auditoría.** `uv audit` publicó 2 avisos nuevos desde el
  allowlist del 2026-12-19 y `14_audit_deps.py` fallaba (`ok: false`,
  `unexpected: 2`):
  - `GHSA-p9cj-vqc4-6qf6` (`transformers`): bypass del pin de modelos en el
    comando `serve`; el pipeline nunca expone endpoints. Corregido solo en
    5.25.0+ → revisión 2027-01-31.
  - `GHSA-rr9w-vmjp-9cg9` (`pillow`): `ImageMath.eval` no se usa; dev-only vía
    matplotlib y sin versión corregida publicada → revisión 2027-03-25.
  Ambos entrados en `security/audit-allowlist.json` con motivo y fecha;
  auditoría vuelve a `ok: true` (8 entradas).
- **Migración a `transformers` 5.x: diferida por congruencia experimental.**
  Los 33 `run_manifest.json` de los trials ya ejecutados registran
  `requirements_lock_sha256 = b39ed320…`, idéntico al `requirements.lock`
  actual. Cambiar `transformers` ahora rompería la comparación
  pre-registrada entre los 14 trials existentes y los 36 restantes de T-701.
  Se difiere hasta cerrar la matriz (TASK.md T-701); el riesgo de 4.57.6
  queda documentado en `SECURITY.md` con fecha de revisión.
- **Deriva documental alineada.** Inventario de scripts 01→15 en `README.md`,
  `PLAN.md`, `ARCHITECTURE.md` y `docs/STATUS.md` (antes 01→13); conteos de
  ADR (28) y tests (34) verificados contra el árbol; ADR-0027 pasa a
  `Accepted`; comentario obsoleto de `configs/matrix_real.yaml` sobre la cadena
  C1 por trial corregido (`trial_pipeline_payloads` ya existe).
- **Verificación.** `ruff check .` y `ruff format --check .` limpios;
  `14_audit_deps.py` `ok: true` (8 avisos permitidos, 0 inesperados);
  `01_prepare_data.py --check` y `06_update_tracking.py --check` en exit 0;
  **suite completa: 458 pruebas en verde, cobertura 89.21 %, 11 min 47 s**
  (tras `6bc2223`, con la retención de tmp nueva; ninguna prueba marcada
  `skip` por cuota de disco).

## Verificación

```bash
uv sync --frozen --all-groups
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

> Nota: si `/tmp` es un tmpfs pequeño, usa `uv run pytest --basetemp=$PWD/.venv/pytest-tmp`
> para no llenarlo (la retención ya está limitada a fallos en `pyproject.toml`).

Pipeline sintético de extremo a extremo (modelo real desde caché):

```bash
uv run python scripts/01_prepare_data.py --config configs/c0_synthetic.yaml
uv run python scripts/02_finetune_c0.py --config configs/c0_synthetic.yaml
uv run python scripts/03_build_c1.py --config configs/c1_synthetic.yaml
uv run python scripts/04_run_attacks.py --config configs/attacks/fgsm.yaml
uv run python scripts/05_compute_metrics.py \
  --run results/runs/EXP-SYNTHETIC-001/run_manifest.json \
  --attacks results/adversarial/attack_runs/EXP-SYNTHETIC-FGSM.json
uv run python scripts/05_compute_metrics.py \
  --run results/runs/EXP-C1-SYNTHETIC/run_manifest.json \
  --attacks results/adversarial/attack_runs/EXP-SYNTHETIC-FGSM.json
uv run python scripts/06_update_tracking.py --check
```

`tests/test_end_to_end.py` ejecuta los scripts en un directorio temporal y
comprueba que los artefactos, hashes, manifiestos y la caché adversarial son
reales. La segunda ejecución del script 04 debe reportar `from_cache: true`.
