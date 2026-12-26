# PLAN.md — Darwin-Finch: plan de desarrollo a nivel código

> Documento de **estrategia**. El desglose ejecutable vive en [`TASK.md`](TASK.md).
> La verdad sobre lo implementado vive en [`docs/STATUS.md`](docs/STATUS.md); la
> especificación objetivo, en [`ARCHITECTURE.md`](ARCHITECTURE.md); el lenguaje
> compartido, en [`docs/CONTEXT.md`](docs/CONTEXT.md).
>
> Línea base verificada el **2026-12-25**: **458 pruebas**, cobertura
> **89.21 %**, 11 min 47 s, `ruff check` y `ruff format --check` limpios y
> auditoría de dependencias con 8 avisos permitidos por la allowlist fechada
> (7 de `transformers` 4.x, 1 de `pillow`).
> Toda la suite usa el checkpoint real de DNABERT-2 (ADR-0025).

---

## 1. Qué es el proyecto y qué no es

**Es** un pipeline de investigación en PyTorch 2.15 / Python 3.12 para medir
robustez adversarial en la predicción de sitios off-target de CRISPR-Cas9 sobre
DNABERT-2-117M, con dos modelos comparables:

- **C0**: clasificador DNABERT-2 afinado sobre CIRCLE-Seq.
- **C1**: C0 transformado por poda estructural y diversidad sináptica, evaluado
  sobre los mismos ejemplos adversariales que C0.

**No es** un producto sanitario, un sistema clínico ni un sistema conforme a
MDR, EU AI Act o IEC 62304. El uso es preclínico, in silico y con revisión
humana obligatoria. El proyecto hace *gap assessment*, no afirma conformidad.

**Dos pistas de trabajo** que no deben confundirse:

| Pista | Artefacto | Estado |
|---|---|---|
| Código | `src/`, `scripts/`, `tests/`, `configs/` | Fases 0–5 cerradas; evaluación empírica real pendiente |
| Tesis | `Tesis_Darwin-Finch_v4.1.docx` | Protocolo redactado; resultados empíricos marcados N/E |

Este plan gobierna la pista de **código**. La actualización de la tesis a v4.2
se referencia solo como tarea de cierre (T-702b).

---

## 2. Línea base verificada

| Comprobación | Comando | Resultado real |
|---|---|---|
| Suite completa | `pytest -q` | **458 pruebas**, sin lane separada |
| Lint | `ruff check .` | Sin hallazgos |
| Formato | `ruff format --check .` | 85 archivos ya formateados |
| Modelo real | checkpoint fijado en caché HF | Toda la suite usa DNABERT-2 real (ADR-0025) |
| Pipeline e2e | `scripts/01`→`06` | Cubierto por `tests/test_end_to_end.py` con `configs/c0_synthetic.yaml` |
| Cobertura | `pytest --cov=darwin_ann --cov-fail-under=80` | **89.21 %** (umbral 80 %) en 11 min 47 s |

Tamaño actual: **10 919** líneas en `src/darwin_ann/`, 33 módulos fuente, 28 ADR
(`docs/adr/0001`–`0028`), 15 scripts y 34 archivos de test.

Lo anterior es lo que está **probado**. Todo lo demás en este plan es una
propuesta.

---

## 3. Árbol de arquitectura

### 3.1 Vista física

```text
Darwin-s-Finch/
├── ARCHITECTURE.md            especificación objetivo (con deriva, ver §3.6)
├── PLAN.md / TASK.md          estrategia y ejecución (este plan)
├── README.md                  puerta de entrada
├── SECURITY.md                modelo de amenazas y riesgos aceptados
├── pyproject.toml             pins exactos + ruff + pytest
├── requirements.lock          export pip con hashes
├── configs/                   base, C0/C1 sintéticos y reales, ataques FGSM/PGD
├── data/                      (ignorado en git) raw, processed, splits
├── models/                    (ignorado) pretrained, c0/{exp_id}, c1/{exp_id}
├── results/                   (ignorado) runs, adversarial, metrics
├── docs/
│   ├── STATUS.md              verdad implementada
│   ├── CONTEXT.md             glosario de dominio
│   └── adr/                   0001–0028
├── scripts/                   01 datos → 15 análisis (solo orquestación)
├── src/darwin_ann/            33 módulos + vendor/GenoArmory
└── tests/                     458 pruebas sobre el checkpoint real
```

### 3.2 Capas y grafo de dependencias real

Extraído de los imports efectivos (`ast`) de `src/darwin_ann/`:

```text
Núcleo sin dependencias internas
  artifacts ─ config ─ device ─ metrics ─ reproducibility

Adaptadores de dominio
  tokenization → config
  runs         → config, artifacts
  tracking     → artifacts
  data         → config, artifacts, reproducibility
  plasticity   → config, artifacts
  attack       → artifacts, device, tokenization
  training     → config, device, evaluation, artifacts, reproducibility, runs
  model        → config, device, evaluation, training   (training: import diferido)

Composición / orquestación
  c1             → model, plasticity, provenance, runs, training
  adversarial_eval → attack, model
  provenance     → attack, plasticity, runs, config
  metrics_report → adversarial_eval, c1, config, metrics, model, provenance, runs
```

**Regla de dependencia observada:** las dependencias apuntan hacia el núcleo
(`config`, `artifacts`, `reproducibility`, `device`, `metrics`), y los scripts
no contienen lógica de dominio. Esto es una arquitectura en capas con puertos y
adaptadores en los puntos correctos.

**Ciclo resuelto (T-006):** `training` ya no importa `model`. La evaluación
pura (`EvalResult`, `evaluate`) vive en `evaluation.py`, que ambos consumen.
`model.finetune_c0` conserva una importación diferida de `training` para no
cargar todo el pipeline al importar el paquete; es una dependencia
unidireccional, no un ciclo a nivel de módulo.

### 3.3 Flujo de datos (01 → 06)

```text
01_prepare_data   → data/processed + data/splits + manifest SHA-256
02_finetune_c0    → models/c0/{exp} + results/runs/{exp}
03_build_c1       → models/c1/{exp} (pesos, máscaras, plasticity.json) + run
04_run_attacks    → results/adversarial/{cache_key}.pt + attack_runs/{exp}.json
05_compute_metrics→ results/metrics/{metric_id}.json (valida procedencia)
06_update_tracking→ bloque entre marcadores de ARCHITECTURE.md (--check)
```

Invariantes ya implementados: C0 y C1 se evalúan sobre el mismo `test` y los
mismos artefactos adversariales; un fallo de procedencia produce `valid=false`,
`Pendiente`, ASR/ΔAUC nulos y ningún JSON parcial; el pipeline nunca inventa un
denominador de ASR.

### 3.4 Artefactos write-once

`artifacts.py` es el único escritor: escritura atómica, hash SHA-256, colisión
explícita (`ArtifactCollisionError`), limpieza si el writer falla, `--force`
deliberado. `runs.py` construye el `RunManifest` (git SHA, entorno, revisión HF,
config resuelta, hashes de datos/splits/pesos). `provenance.py` es el único punto
de verificación fail-closed para runs, ataques y checkpoints C1.

### 3.5 Mapa de pruebas

| Área | Archivo(s) | Pruebas |
|---|---|---|
| Configuración estricta | `test_config.py` | 19 |
| Datos, bulges, splits | `test_data.py` | 25 |
| Tokenización y seam | `test_tokenization.py` | 18 |
| Ataques y caché | `test_attack.py` | 13 |
| Plasticidad y máscaras | `test_plasticity.py` | 14 |
| C1 build/load | `test_c1.py` | 11 |
| Métricas e IC | `test_metrics.py` | 12 |
| Reporte de métricas | `test_metrics_report.py` | 10 |
| Procedencia | `test_provenance.py` | 2 |
| Reproducibilidad | `test_reproducibility.py` | 7 |
| Runs/manifiestos | `test_runs.py` | 13 |
| Artefactos | `test_artifacts.py` | 13 |
| Tracking | `test_tracking.py` | 5 |
| Modelo/entrenamiento | `test_model.py` | 8 |
| Evaluación C1 | `test_adversarial_eval.py` | 7 |
| End-to-end | `test_end_to_end.py` | 5 |
| Empaquetado/lock | `test_packaging.py` | 3 |
| Vendor | `test_vendor.py` | 1 |
| Pipeline DNABERT-2 | `test_dnabert2_pipeline.py` | 1 |

### 3.6 Hallazgos estructurales

| ID | Hallazgo | Severidad | Acción |
|---|---|---|---|
| A-01 | Dependencia bidireccional `model ↔ training` (import diferido) | Alta | **Resuelta (T-006)**: evaluación en `evaluation.py`; `training` ya no importa `model` |
| A-02 | `attack.py` concentra 1031 líneas y ~25 funciones (token space, ataques, caché, selección); es profundo pero empieza a ser un módulo múltiple | Media | **Decidida (ADR-0019)**: no extraer hasta que se dispare un umbral falsable |
| A-03 | **Semántica de C1 divergente**: el código define C1 = poda + diversidad (+ recovery opcional); la tesis define C1 = Darwin-Finch completo (poda, diversidad, homeóstasis, TTA/OOD, ensemble) | Alta | T-304 |
| A-04 | **Nomenclatura múltiple**: `Darwin-Finch` (tesis), `Darwin-ANN` (README), `darwin-ann` (paquete), `darwin_ann` (módulo), `Darwin-s-Finch` (directorio) | Media | **Decidida (T-004)**: ADR-0016 fija Darwin-Finch como nombre canónico |
| A-05 | `ARCHITECTURE.md` derivaba de la realidad: listaba `datasets`, `accelerate`, `peft`, `mlflow` y `scipy` aunque `pyproject.toml` no los declara; el árbol mostraba ADR 0005–0010 y rutas sin sufijo `_mock` | Alta | **Resuelta (T-002)** |
| A-06 | `docs/STATUS.md` fechado 2026-11-08, 40 días antes de esta línea base | Baja | **Resuelta (T-003)** |
| A-07 | Split implementado 80/10/10 guía-disjunto con K-fold y holdout cromosómico opcionales; la tesis declara 70/15/15. El extracto real tiene 11 secuencias únicas, así que el holdout deja una guía en test | Alta | **Decidida (T-107)**: 80/10/10 agrupado por secuencia única de guía, condicionado a fuente ampliada (NAR 2020); K=5 pasa a análisis secundario. Tesis v4.2: protocolo (T-702a) y resultados (T-702b) |
| A-08 | ASR del código restringe el denominador a aciertos limpios; la tesis no fija esa definición en las tablas de hipótesis | Media | T-401 |

---

## 4. Análisis contra estándares frontera y buenas prácticas

Niveles: **Adoptado** (implementado y probado), **Parcial** (hay artefacto pero
falta verificación), **Pendiente** (no existe), **Fuera de alcance** (declarado).

| # | Dimensión | Referencia frontera | Evidencia en el repo | Nivel |
|---|---|---|---|---|
| 1 | Descripción arquitectónica | ISO/IEC/IEEE 42010:2022; arc42 | `ARCHITECTURE.md` con vistas de módulos, contratos y despliegue, alineado con el código (T-002); sin tabla vista→evidencia | **Parcial** |
| 2 | Módulos profundos | Ousterhout, *A Philosophy of Software Design*; vocabulario de `skills-main/.../improve-codebase-architecture` | 5 módulos núcleo sin dependencias internas; interfaces pequeñas (`compute_attack_metrics`, `write_once`, `load_c1`); `attack.py` como módulo profundo grande | **Adoptado** con A-02 |
| 3 | Puertos y adaptadores | Arquitectura hexagonal (Cockburn) | `TokenSpace` como interfaz pequeña con un adaptador (`HFTokenSpace`); `device.resolve_device`; escritores de artefactos | **Adoptado** |
| 4 | Regla de dependencias y aciclicidad | Principio de dependencias acíclicas | Grafo de §3.2 sin ciclos a nivel de módulo (T-006) | **Adoptado** |
| 5 | Secure by design / fail-closed | NIST SSDF SP 800-218; principio de fallo cerrado | `provenance.py` verifica hashes y falla con `ProvenanceError`; write-once; sin secretos en el repo; CI con `contents: read` y `persist-credentials: false` | **Adoptado** en procedencia; ledger con cadena de hashes y HMAC implementado; **Pendiente** API/KMS |
| 6 | Reproducibilidad | Semilla única, determinismo, versiones inmutables | `set_global_seed` con `use_deterministic_algorithms(True)`; revisión HF de 40 hex; lock con hashes; manifiestos por run | **Adoptado** |
| 7 | Cadena de suministro | NIST SSDF; SLSA (niveles de procedencia) | Pins exactos, `uv.lock` autoritativo, export con hashes, Dependabot, auditoría contra allowlist fechada, Actions fijadas por SHA (T-005) | **Parcial**: la auditoría bloquea avisos nuevos vía allowlist fechada; 7 avisos únicos de `transformers` 4.x y 1 de `pillow` siguen aceptados con fecha de revisión; `trust_remote_code=True` es riesgo aceptado documentado; la migración a 5.x es T-007 |
| 8 | Testing | Pirámide de pruebas, pruebas de contrato, property-based testing | 458 pruebas con modelo real + e2e; umbral de cobertura 80 % (actual 89.21 %); sin Hypothesis ni mutation testing | **Parcial** |
| 9 | Observabilidad | Logs estructurados, métricas, trazas (OpenTelemetry) | JSON write-once por run; no hay logging estructurado ni métricas de runtime | **Pendiente** |
| 10 | MLOps y model governance | Model Cards (Mitchell et al., 2019); Datasheets (Gebru et al., 2021) | Manifiestos y tracking por marcadores; no hay model card automatizada, dataset card ni registro de experimentos más allá de JSON | **Parcial** |
| 11 | Datos y privacidad | GDPR art. 9; LFPDPPP | Extracto CIRCLE-Seq real no versionado; `data/` ignorado; dataset card (`docs/DATASET.md`), DPIA (firmada solo por el estudiante) e inventario de licencias (SBOM) presentes | **Parcial**: revisión institucional `[PENDIENTE: ITI]` |
| 12 | Gobernanza de IA | NIST AI RMF 1.0; ISO/IEC 42001; EU AI Act | Gap assessment en `docs/CLASSIFICATION_MEMO.md` y en la tesis; el repo no afirma conformidad | **Parcial** (declarado) |
| 13 | Documentación viva | ADR (Nygard); `CONTEXT.md`; `STATUS.md` | 24 ADR, glosario y estado alineados (T-002/T-003/T-004) | **Adoptado** |
| 14 | Evaluación estadística | IC, corrección múltiple, pre-registro | Bootstrap de ASR/ΔAUC, K-fold agrupado, Holm-Bonferroni, AUPRC/ECE y runner multi-semilla implementados; falta ejecución real | **Implementado**, sin resultados reales |

**Lectura de conjunto:** el proyecto es fuerte en lo que un revisor de ingeniería
mira primero (procedencia, determinismo, contratos, pruebas, suministro) y débil
en lo que un revisor científico mira después (datos reales, métricas completas,
baselines, ablaciones, estadística). El plan prioriza cerrar la segunda brecha
sin degradar la primera.

---

## 5. Lo ya desarrollado: funcional y seguro

### 5.1 Funcional (verificado por pruebas)

El inventario capacidad → módulo → evidencia por prueba vive en
`docs/STATUS.md` (§Contratos verificados, Fases 1–5). Aquí no se duplica: los
conteos de tests cambian con cada tarea y una copia solo puede quedarse atrás.

### 5.2 Seguro (propiedades demostradas)

1. **Procedencia fail-closed**: ningún peso, ataque o checkpoint C1 se carga sin verificar hashes y sidecars.
2. **Inmutabilidad de artefactos**: write-once con detección de colisión; nunca sobrescritura silenciosa.
3. **Modelo remoto fijado**: `ModelConfig` exige revisión de 40 hex; se rechazan ramas y etiquetas flotantes.
4. **Ataques restringidos**: solo sobre `test`; los tokens especiales y gaps nunca se modifican.
5. **Reproducibilidad**: semilla única, algoritmos deterministas, `CUBLAS_WORKSPACE_CONFIG`, generadores derivados.
6. **CI de mínimo privilegio**: `contents: read`, sin persistencia de credenciales, concurrencia con cancelación y acciones fijadas por SHA de commit.
7. **Dependencias verificables**: pins exactos, lock autoritativo y export con hashes.

### 5.3 Qué NO significa "seguro"

- No es un sandbox: `trust_remote_code=True` ejecuta código remoto de HF; se mitiga fijando revisión, no aislándolo.
- No hay auditoría externa ni certificación.
- Las GitHub Actions se referencian por SHA completo (T-005).
- No hay ledger, API gateway, KMS/HSM ni DPIA implementados; son diseño en la tesis.
- La suite completa (incluido el pipeline DNABERT-2) se ejecutó en esta línea base.

---

## 6. Lo planeado: brechas priorizadas

Las brechas vivas están en `TASK.md` (épicas E0–E7): datos reales y partición
primaria (E1), baselines y C1 completo (E2), ejecución real (E7), gobernanza
(E5) y cierre (E6). Aquí solo se conserva el calendario de la §7.

---

## 7. Hoja de ruta por rebanadas

Alineada con el horizonte de 16 semanas de la tesis. Cada rebanada es una
**rebanada vertical**: deja el repo ejecutable, probado y documentado.

| Semanas | Objetivo | Épicas | Compuerta de salida |
|---|---|---|---|
| 1–2 | Congelar protocolo, datos y contratos de evaluación | E0, E1 | Split por homología/cromosoma probado; ARCHITECTURE sin deriva; ADR de nomenclatura y C1 |
| 3–4 | Métricas completas y estadística | E3 | AUPRC/ECE/recall/calibración/Holm con pruebas; runner multi-semilla |
| 5–10 | Baselines, ablaciones y C1 completo | E2 | 10 condiciones ejecutables; homeostasis/TTA/ensemble con contrato |
| tras E1 | Ejecución real: tracer bullet → C1 → matriz → resultados | E7 | Un resultado real con procedencia, gate de sanidad superado y presupuesto respetado; H1–H3 con veredicto |
| 11–14 | Experimentos reales y presupuesto | E4 | Tablas con resultados reales; GPU-h y energía justificados |
| 15–16 | Gobernanza, tesis y defensa | E5, E6 | Model card, DPIA, ledger, SBOM; tesis v4.2 y release v0.2.0 |

**Regla de rebanada:** ninguna fase se declara cerrada si deja una tabla de la
tesis en `N/E` sin justificación o si introduce una cifra no medida.

---

## 8. Compuertas de calidad (Definition of Done)

Toda tarea de `TASK.md` cierra solo si cumple las seis:

1. **G1 Pruebas**: comportamiento nuevo cubierto por una prueba de contrato; suite completa verde (siempre con el checkpoint real).
2. **G2 Procedencia**: todo artefacto nuevo pasa por `write_once` y queda en un manifiesto verificable.
3. **G3 Documentación**: ADR si la decisión es difícil de revertir; `STATUS.md` actualizado; término nuevo en `CONTEXT.md`.
4. **G4 Sin conformidad**: ninguna afirmación de cumplimiento regulatorio; solo evidencia y brecha.
5. **G5 Honestidad métrica**: `N/E`, `N/D` y "No concluyente" nunca se convierten en cero ni en un número inventado.
6. **G6 Presupuesto**: si consume cómputo, se registra GPU-h y justificación.

---

## 9. Riesgos y mitigaciones

| Riesgo | Prob. | Impacto | Mitigación |
|---|---|---|---|
| No obtener el extracto real de CIRCLE-Seq | Media | Alto | T-101 con fecha límite en P0; si no llega, la tesis mantiene N/E explícito y no se simula evidencia |
| El presupuesto 60–80 GPU-h no alcanza para 10 condiciones × 10 trials × K=5 | Alta | Alto | T-501: aritmética explícita y regla de reducción (menos trials o menos condiciones, nunca menos honestidad) |
| Deriva tesis–código (C1, split, ASR) | Alta | Alto | ADR únicos (T-304, T-401) y matriz de congruencia |
| Complejidad de `attack.py` | Media | Media | T-206 solo si la métrica de crecimiento lo exige; no refactor por estética |
| Refs. flotantes en CI (Actions por etiqueta) | Media | Media | Mitigado (T-005): Actions fijadas por SHA |
| Ciclo `model ↔ training` | Alta | Media | Resuelto (T-006) |
| Docs desactualizados | Alta | Media | Mitigado (T-002/T-003); G3 lo mantiene |

---

## 10. Convenciones

- Código, identificadores, docstrings y ADR en **inglés**; documentación de usuario y mensajes de error en **español** (`docs/CONTEXT.md`).
- `exp_id` inmutable y descriptivo; nunca se reescribe un run.
- Un cambio de configuración = YAML nuevo + `exp_id` nuevo; no hay overrides por CLI.
- Commits pequeños y verificables; cada tarea de `TASK.md` referencia su ID en el mensaje.
- No se introduce un término nuevo sin discutirlo en `CONTEXT.md`.

---

## 11. Protocolo primario e integridad de particiones (2026-12-19)

### Decisión

- **Protocolo primario:** 80/10/10 agrupado por **secuencia única de guía**
  (y homología ≥ 0.8), condicionado a una fuente ampliada que permita al menos
  **2 grupos en `val` y 2 en `test`**. `guide_id` queda como procedencia
  (réplicas por línea celular), nunca como unidad de independencia.
- **Fuente:** NAR 2020 (Yan et al., `10.1093/nar/gkaa930`, CC BY 4.0) como
  fuente primaria, con `source_assay` compuesto declarado. Tsai et al. (2017)
  se conserva como validación cruzada de la ingesta.
- **K=5:** análisis secundario de robustez, no criterio de aceptación. Con 16
  grupos y `min_holdout_groups=2` es **infactible**; K=4 es el mayor K válido.
  Se registra la limitación en lugar de relajar el gate.
- **Cuarentena de targets:** antes de particionar se retiran los targets que
  forman pares casi duplicados (identidad ≥ 0.9) entre guías distintas; la
  operación es determinista y su manifiesto registra cada target (ADR-0023).
- **Negativos:** derivados **por partición y por fold**, después de asignar
  grupos, con donantes de secuencia de guía distinta, `label=0` = "negativo
  derivado" (nunca "no cortable demostrado").
- **Identidad de registros:** IDs de negativos direccionados por contenido
  (hash del par `guide_seq`/`target_seq`), nunca contadores locales que
  colisionan entre particiones.
- **Manifiestos:** esquema v2 con protocolo, unidad de agrupación, política de
  negativos realizada, conteos por grupo y hashes. Un manifiesto v1 se rechaza
  al cargar; no se interpreta con reglas nuevas.
- **Fallo cerrado:** si el gate de grupos, clases, fugas o IDs no se cumple, no
  se escriben splits ni folds inválidos. `--check` reporta la viabilidad sin
  escribir.

### Fases de ejecución

| Fase | Alcance | Criterio de aceptación | Estado |
|---|---|---|---|
| F1 | Integridad P0: identidad por `guide_seq`, negativos por partición, IDs únicos, folds con negativos, manifiesto v2, validación al cargar | Pruebas de contrato nuevas en rojo antes y verde después; suite completa verde; ningún split real inválido escrito | **Completada (T-107–T-111)** |
| F2 | NAR 2020, `--check` real y regeneración del split 80/10/10 | Gate: ≥2 grupos en `val`/`test`, ambas clases, sin fugas de `guide_seq`/targets, IDs únicos; dataset card con versión y hashes | **Completada (T-112)**: 12/2/2 grupos, `exit 0` |
| F3 | Rigor estadístico y pre-registro | IC por grupo/fold, ASR y umbrales H1–H3 alineados con la tesis | **Completada (T-113)**; tesis pendiente (T-702a) |
| F4 | Tesis v4.2 | `Tabla M.1`, 80/10/10 agrupado, N/E honesto, formato ITI | Protocolo generado y en Chicago autor-fecha con índices recalculados (T-702a cerrada); poblado pendiente (T-702b) |
| F5 | Ejecución experimental real | Resultados solo si existen; si no, N/E | T-705 desbloqueada; T-706, T-701 y T-703–T-704 dependen de resultados; ver §12 |

### Riesgos

- El benchmark NAR tiene 16 grupos: 80/10/10 solo cabe como 12/2/2 con
  tolerancia por granularidad, y K=5 no cabe con dos grupos por fold de
  validación. K=4 es el mayor K válido.
- `write_once` obliga a usar un directorio de splits nuevo por protocolo;
  reescribir el anterior no es una opción válida.
- La potencia estadística es de nivel de grupo, no de registro: los IC deben
  agruparse por guía/fold.

---

## 12. Ejecución real del modelo hasta resultados (S9, 2026-12-19)

Redactado con `skills-main/`: `zoom-out` para el mapa, `to-prd` para el
problema y las decisiones, `to-issues` para el corte vertical, `tdd` solo para
el código que la ejecución fuerce e `improve-codebase-architecture` para la
deuda que destape.

### 12.1 Problema

Sin resultados biológicos reales al abrir esta sección: H1–H3 estaban en
`N/E` y la única evidencia era sintética. Hoy ya hay runs reales
(`EXP-REAL-TRACE`, C1.0–C1.3) sobre el split primario; H1–H3 siguen en `N/E`
hasta la matriz definitiva. Los datos sintéticos demuestran que el pipeline no
se rompe; no demuestran nada del dominio.

### 12.2 Solución

Ejecutar el modelo real DNABERT-2 sobre el split primario y producir resultados
con procedencia, gate de sanidad y presupuesto medido. La rebanada es vertical:
datos → tokenizer → C0 → gate → ataque → C1 → métricas → agregación → figuras y
tracking, y solo se da por hecha si deja una tabla poblada o un `N/E` explícito.

### 12.3 Restricciones verificadas de la máquina

| Recurso | Valor |
|---|---|
| GPU | RTX 4050 Laptop, **6 GB VRAM**, 115 W |
| Driver / CUDA | 620.85 / CUDA 13.5 |
| PyTorch | 2.15.0+cu132, `cuda.is_available()=True` |
| CPU / RAM | 16 hilos / 15 GB |
| Config real | `max_length: 128`, `batch_size: 32`, `use_amp: true`, `folds: 1` (K=5 infactible) |

`training.py` rechaza SAM con AMP (`use_amp: false` obligatorio para SAM): esa
condición cuesta ~2× GPU-h y entra en la aritmética desde el principio.

### 12.4 Corte en rebanadas (to-issues)

| Slice | Tipo | Qué atraviesa | Entregable | Criterio de aceptación | Presupuesto |
|---|---|---|---|---|---|
| **S9a** | HITL | 1 semilla, 1 fold, C0, FGSM | `results/runs/EXP-REAL-TRACE` + fila real de tracking | `clean_auc_c0 >= max(0.55, random_auc + 0.05)`; procedencia verificada; `t_trial` medido y registrado | ≤ 2 GPU-h |
| **S9b** | AFK | C0 vs C1.0–C1.3 sobre los mismos artefactos adversariales | ΔAUC y ASR por condición con IC agrupado | C1 no gana AUC limpia por construcción; ΔAUC con `unit`/`n_groups`; H1/H2 provisionales | ≤ 6 GPU-h |
| **S9c** | AFK | 10 condiciones × semillas × folds vía `09_run_matrix.py --execute` | `results/matrix/EXP-MATRIX-REAL/` con `summary.json` por trial | presupuesto respetado o `BudgetExceededError` registrado; reanudable; write-once | ver 12.5 |
| **S9d** | HITL | Agregación por fold → inferencia → figuras → tablas | Tablas 4.3–4.6 pobladas; H1–H3 con veredicto, IC 95 % y umbral | cero cifras inventadas; lo no medido queda `N/E` | 0 GPU-h |

S9a es la clave: **mide `t_trial` de verdad**; la matriz no se planifica con un
tiempo supuesto.

### 12.5 Aritmética de presupuesto

`H = N_trials × t_trial / 60`, con `t_trial` medido en S9a (hipótesis de trabajo:
10 min).

- Primario (80/10/10, sin folds): 10 condiciones × 10 semillas = **100 trials ≈ 16.7 h**.
- Secundario K=4 restringido a C0 y C1.3: 2 × 10 × 4 = **80 trials ≈ 13.3 h**. Las
  10 condiciones en K=4 serían 400 trials ≈ 66.7 h y **rompen el techo de 80 GPU-h**
  con SAM y ablaciones; K=5 ni siquiera es factible con 16 grupos.
- Sobrecoste SAM (sin AMP): ≈ **+1.7 h**.
- Reserva para ablaciones DP5: 15 h.
- **Total ≈ 50 h** sobre 60–80. Si `t_trial` medido es 20 min, el total ronda 80 h
  y se aplica la regla de reducción: **5 semillas**, nunca menos honestidad.
- **Medición S9a (2026-12-20):** C0 real con 5 épocas = 22 min 48 s de pared
  (0.38 GPU-h); FGSM con 3 epsilon = 3 min 22 s (0.056 GPU-h); métricas ≈ 1 min
  47 s. La hipótesis de 10 min queda sustituida por ≈ 0.44 GPU-h por trial C0
  con un manifiesto de ataque. SAM sigue sin medirse; T-701 debe recalcular la
  aritmética con estos valores antes de lanzar S9c.
- **Medición S9b parcial (2026-12-20):** C1.0 y C1.1 reales con recuperación de
  1 época = 6m00s y 6m28s de pared (≈0.10 GPU-h cada uno en VRAM de 6 GB,
  batch 32). El C1.1 de esa fecha dependía del batch en evaluación y queda
  superseded (ADR-0026).
- **Medición S3 (2026-12-22):** `EXP-C1.1-REAL-TRACE-V2` (6m32s, RSS 5.5 GB)
  con homeóstasis determinista: AUC limpia 0.6424 idéntica al recargar, ΔAUC
  FGSM 0.1223, sanidad superada (umbral 0.55). C1.2 sobre V2: 0.6424/0.1222.
  C1.3 ensemble C0+C1.0+V2: 0.7248/0.0550. Ninguna variante C1 supera a C0
  (0.8189/0.0386): DP3 no apoya H1/H2 a escala tracer. SAM completo
  medido: 14m32s en 1 época sin AMP (872.8 s/época, 3.2× C0, `EXP-SAM-TIMING`);
  un trial de 5 épocas ronda 72 min y exige subir el timeout por trial. La
  matriz real queda como etapa 1 de 50 trials con `configs/matrix_real.yaml`.
- **Presupuesto completo medido (2026-12-22):** con una época real por
  condición: C0 273.6 s, AdvTrain 626.5 s, FreeLB 1195.0 s, ADFAR 824.1 s y
  RobustSAM 872.8 s por época. Etapa 1 (50 trials × 5 épocas) = **52.67 GPU-h**
  de 80; quedan 27.33 para etapa 2. Un trial de FreeLB ronda 100 min, así que la
  ejecución exige `--timeout-seconds 7200`. Además, la matriz no podía
  ejecutarse con semillas distintas de 42: el seed del split es procedencia del
  artefacto de datos, no semilla del trial (ADR-0027).

### 12.6 Preflight obligatorio de S9a

1. Sonda de VRAM (medida 2026-12-19 con pesos reales, secuencia sintética y bf16): batch 32 entra con pico 3.31 GiB y 223 ms/paso; 16 → 2.44 GiB / 130 ms; 8 → 2.21 GiB / 94 ms. Se conserva `batch_size: 32`. Falta medir SAM (sin AMP) y C1 con recovery, que consumen más memoria y tiempo.
2. AMP `bf16` si `torch.cuda.is_bf16_supported()`; si no, `fp16` con `GradScaler`.
3. SAM con `use_amp: false`; el sobrecoste se documenta.
4. Determinismo CUDA con `CUBLAS_WORKSPACE_CONFIG`; un trial no reproducible se marca, no se promedia.
5. `--timeout-seconds` 5400 para C1 con recovery.
6. Reanudación: `09_run_matrix.py --resume` valida cada trial escrito, lo reutiliza y suma sus GPU-h al presupuesto; sin `--resume` un trial existente aborta antes de gastar cómputo.

### 12.7 Decisiones de prueba (tdd)

Sonda de batch/VRAM, reanudación de matriz, propagación de IDs de grupo a
`metrics_report` y separación de la fila limpia respecto del manifiesto de
ataque implementadas con pruebas de contrato. Queda pendiente un test de
comportamiento por cada implementación nueva que fuerce la ejecución real;
nunca tests en bloque.

### 12.8 Fuera de alcance

Nada de conformidad regulatoria (MDR, EU AI Act, IEC 62304), nada de síntesis ni
secuencias reales en git, y ninguna cifra sin medición.

### 12.9 Reglas de honestidad

- Si `--check` del split no da exit 0, S9 no arranca: se registra el bloqueo.
- Si el gate de sanidad falla, el run queda con `sanity_passed=false` y no entra
  en la matriz.
- Si se agota el presupuesto, se para y se documenta la reducción aplicada.
- `N/E` es un resultado válido; un número inventado no.
