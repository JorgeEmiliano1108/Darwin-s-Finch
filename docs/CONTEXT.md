# CONTEXT — Glosario de dominio

Vocabulario compartido por código, tests, documentos y agentes. Si un término no
está aquí, se discute antes de introducirlo.

## Convención de idioma

- Código, identificadores, docstrings y ADRs: **inglés**.
- Documentación de usuario (`README`, `ARCHITECTURE`, `STATUS`, este glosario):
  **español**.
- Mensajes de error de usuario: **español**.

## Identidad del proyecto

**Darwin-Finch**
Nombre canónico del proyecto y del modelo. La distribución sigue siendo
`darwin-ann` y el módulo importable `darwin_ann`; `Darwin-ANN` está en desuso
como nombre de prosa y `Darwin-s-Finch` es solo el directorio de checkout.
Ver ADR-0016.
_Evitar_: Darwin-ANN, Darwin-s-Finch (como nombre del proyecto).

## Dominio CRISPR

**Guide (guía)**
Secuencia de 20 nt que dirige Cas9 a un locus. En los datos se identifica con
`guide_id`; varias observaciones pueden compartir la misma guía.
_Evitar_: sgRNA, target (para la guía).

**Target / off-target site**
Secuencia genómica alineada contra la guía. `target_seq` tiene la misma longitud
alineada que `guide_seq` (puede incluir gaps).
_Evitar_: sitio, región.

**On-target**
El locus que coincide exactamente con la guía (0 mismatches).

**Off-target**
Un locus con uno o más mismatches o bulges respecto de la guía. La etiqueta
`label=1` indica un off-target activo; `label=0`, un negativo.

**Bulge**
Posición alineada con gap en una de las dos secuencias.
- Gap en `target_seq` ⇒ **DNA bulge**.
- Gap en `guide_seq` ⇒ **RNA bulge**.
- Sin gaps ⇒ `bulge_type = none`.
Ver ADR-0006.

**Mismatch**
Posición alineada donde ambas secuencias tienen una base `ACGT` distinta. Los
gaps no cuentan como mismatch.

**CIRCLE-Seq**
Ensayo de secuenciación que originó el primer extracto real. No es el único
`source_assay`: el contrato acepta cualquier ensayo declarado no vacío como
procedencia (ADR-0023). El benchmark NAR 2020 se registra como
`Yan2020-benchmark` porque agrega varias técnicas, y Tsai se conserva como
validación cruzada.

**source_assay**
Procedencia del dato, no una constante del contrato. Debe declararse siempre y
nunca vaciarse para forzar una validación.

## Modelos y ataques

**C0**
Clasificador binario DNABERT-2-117M afinado sobre CIRCLE-Seq. Es el modelo base.

**C1**
Familia de modelos derivados de C0 por mecanismos de plasticidad, no un modelo único. Etiquetas: `C1.0` poda + diversidad; `C1.1` + homeóstasis; `C1.2` + TTA/OOD selectiva; `C1.3` + ensemble (Darwin-Finch completo). Debe conservar la interfaz de clasificación de C0 y declarar sus mecanismos activos. Ver ADR-0018.

**AdvTrain**
Entrenamiento adversarial estándar: el modelo se optimiza sobre ejemplos
adversariales generados en cada batch con el mismo núcleo FGSM/PGD. Es una
condición baseline, no Darwin-Finch.

**FreeLB**
Baseline de entrenamiento adversarial "libre": la perturbación se inicializa
aleatoriamente, asciende varios pasos y la pérdida es la media de la
trayectoria. La implementación del proyecto opera sobre tokens L0, no sobre
embeddings continuos; es una adaptación conceptual.

**ADFAR**
Entrenamiento adversarial con dispersión de características: además de la
entropía cruzada limpia, penaliza `1 − coseno(features limpias, features
adversariales)` con peso β. Adaptación del planteamiento de Zhang y Wang (2019).

**SAM (Sharpness-Aware Minimization)**
Optimizador en dos pasos: asciende a un punto cercano de mayor pérdida (radio
ρ) y desciende desde ahí. "Robust SAM" combina SAM con entrenamiento
adversarial. No está soportado con AMP.

**Homeóstasis**
Mecanismo de plasticidad DP3 que regula la media y la varianza de las
activaciones hacia valores objetivo μ₀ y σ₀² con coeficiente λ: λ=0 es no-op y
λ=1 estandariza por completo. En entrenamiento normaliza con las estadísticas
del batch y acumula estadísticas de ejecución; en evaluación usa esas
estadísticas congeladas, de modo que el resultado no depende del batch ni del
orden (ADR-0026).

**TTA (adaptación en inferencia)**
Ajuste acotado en inferencia: un paso de descenso de entropía sobre una
temperatura única, activado solo por OOD o baja confianza. No persiste cambios.

**OOD (out-of-distribution)**
Entrada cuya puntuación de Mahalanobis supera el umbral calibrado sobre datos de
referencia. El score usa la distancia a la media de clase más cercana con una
precisión compartida.

**Ensemble**
Combinación ponderada de varios modelos. Se reporta la media de logits, la
desviación de probabilidades entre miembros y el acuerdo.

**Trial**
Una celda condición × semilla × fold. Se identifica con `trial_id` y se persiste
write-once con sus métricas y su costo en GPU-h. Una condición puede ser un
único run C0 o una cadena C0 → ataque → C1: el ataque se genera sobre el C0 del
trial y C1 se evalúa con esos mismos artefactos transferidos.

**Clean AUC**
ROC-AUC de C0/C1 sobre el split `test` sin perturbar.

**Adversarial example**
Secuencia de entrada con un número limitado de tokens sustituidos que cambia (o
busca cambiar) la predicción del modelo.

**L0 budget / epsilon**
Fracción máxima de posiciones elegibles que pueden sustituirse. Valores
aprobados: `{0.01, 0.05, 0.10}`. `epsilon` es un presupuesto L0, no una norma
continua.

**Token space**
Seam que expone qué ids pueden sustituirse (`candidate_ids`), cuáles son
especiales y una identidad estable para la caché. Único adaptador:
`HFTokenSpace` (DNABERT-2). Ver ADR-0010.

**FGSM**
Token FGSM no dirigido en un solo paso: se puntúa cada sustitución `ACGT` por su
efecto de primer orden y se aplican las `k` mejores posiciones. `k` se calcula
sobre posiciones elegibles (`attention_mask=1` y token candidato).

**PGD**
Token PGD nativo e iterativo sobre el mismo `TokenSpace`: repite el paso de
FGSM desde la secuencia adversarial actual y proyecta a la bola L0 alrededor de
la secuencia limpia. No delega en GenoArmory. Ver ADR-0010.

**Ataque discreto factible**
FGSM de un paso restringido a posiciones biológicamente sustituibles:
`protected_positions` (por ejemplo, la PAM) no se modifican, no se puntúan y no
cuentan en el presupuesto L0 elegible.

**Adversarial cache**
Artefacto write-once en `results/adversarial/{cache_key}.pt` más un sidecar
`.json` con su SHA-256. La clave cubre modelo, split, token space, longitud,
ataque, epsilon, iteraciones y semilla; no incluye `exp_id`.

**ASR (Attack Success Rate)**
`|{i: clean_preds[i] == labels[i] and adv_preds[i] != labels[i]}|` dividido entre
los aciertos limpios. Sin aciertos limpios, ASR es `None` (no concluyente),
nunca `0.0`; la fila no es válida.

**Bootstrap agrupado (cluster bootstrap)**
Remuestreo con reemplazo de **grupos completos** (secuencia única de guía o
fold) en lugar de registros sueltos. Los registros de un mismo grupo están
correlacionados, así que remuestrear registros subestima el ancho del
intervalo. El resultado declara `unit` (`record`/`group`) y `n_groups`. Ver
ADR-0022.

**Delta AUC**
`Clean AUC - Adv AUC`.

**AUPRC**
Área bajo la curva precisión-recall (average precision) usando la probabilidad de la clase positiva. Es la métrica principal bajo desbalance: un predictor constante puntúa en la tasa de positivos, no en 0.5 como ROC-AUC.

**ECE (Expected Calibration Error)**
Error de calibración con bins de igual ancho sobre la confianza (máxima probabilidad softmax) frente a la exactitud:
`ECE = Σ_b (n_b / N) · |exactitud_b − confianza_b|`. Un ECE bajo no garantiza buen rendimiento; mide si la confianza declarada coincide con la frecuencia observada.

**Recall @ FPR**
TPR interpolado sobre la curva ROC en una tasa de falsos positivos fijada (por defecto 1 %). Cuantifica cuántos off-target se detectan cuando solo se tolera un 1 % de falsos positivos.

**Attack coverage**
Fracción de ejemplos del split que el ataque realmente modificó dentro de la
máscara de atención, con su conteo de tokens cambiados. Bajo el espacio de
tokens de una sola base (ADR-0010) muchos ejemplos no admiten sustitución; una
cobertura baja se reporta como límite del ataque, nunca como robustez
(ADR-0024). Cada fila de métricas declara además `n_positive` y el desglose de
aciertos limpios por clase, porque con prevalencia positiva de 0.358 % la
accuracy y el denominador de ASR se dominan por verdaderos negativos.

**Temperature scaling**
Calibración post-hoc que divide los logits por un único escalar `T > 0` ajustado por máxima verosimilitud en validación. No cambia el ranking ni las predicciones; solo la confianza. Se evalúa en test, nunca se ajusta en test.

**Reliability diagram**
Bins de igual ancho que comparan la confianza media (máximo softmax) con la exactitud media. Un bin vacío se reporta como `None`, no como cero.

**Holm-Bonferroni**
Corrección de comparaciones múltiples que ordena las `p` y aplica multiplicadores decrecientes `(m − i + 1)`, garantizando el control del error por familia sin suponer independencia.

**Effect size (d_z)**
Diferencia media pareada dividida entre la desviación estándar de las diferencias. Se reporta junto con la `p` porque una `p` pequeña no implica un efecto grande.

**Veredicto de hipótesis**
Tres estados explícitos: `Se apoya` (criterio numérico cumplido y prueba significativa), `No se apoya` (significativa pero el criterio falla) y `No concluyente` (sin significancia o sin evidencia). Nunca se usa "se confirma" ni "se rechaza" por ausencia de datos.

## Datos y ejecución

**Split**
Partición `train`/`val`/`test` con grupos disjuntos por **identidad de guía**
(secuencia única normalizada, homología ≥ umbral y cromosoma opcional).
`guide_id` es procedencia, no unidad independiente. Ratios objetivo 80/10/10
por registros, estratificados por `label`. El protocolo primario es el holdout
80/10/10 con ≥2 grupos en `val`/`test`; K-fold es análisis secundario. Ver
ADR-0008, ADR-0017 y ADR-0021.

**Fold**
Una de las K particiones de validación del conjunto de desarrollo: el resto
entrena y el test exterior permanece fijo. K configurable (2–10); las
particiones se escriben en `splits_dir/folds/fold_{i}` con manifiesto propio.
Los negativos se derivan por fold, después de partir.

**Ledger de auditoría**
Cadena de registros con hash encadenado. Guarda el HMAC de la secuencia, la
versión del modelo y los flags; nunca la secuencia cruda. La lectura verifica la
cadena y falla cerrada ante cualquier alteración.

**Run / `exp_id`**
Una ejecución identificada por `exp_id` (p. ej. `EXP-MOCK-001`). Es write-once:
nunca se sobrescribe. Manifiesto en `results/runs/{exp_id}/run_manifest.json`;
pesos en `models/{modelo}/{exp_id}/`. Ver ADR-0009.

**Manifiesto**
`RunManifest`: procedencia completa de un run (git SHA, versiones, revisión HF,
hashes de datos/splits, semilla y configuración resuelta).

**Synthetic dataset**
Dataset CIRCLE-Seq generado de forma determinista a partir de secuencias ACGT
sintéticas. Se escribe con `write_once` y se ingesta por el mismo camino que los
datos reales. Es el único doble admitido: el modelo y el tokenizer son siempre
el checkpoint real fijado (ADR-0025).

## Vocabulario de arquitectura

Se usa el de `skills-main/skills/engineering/improve-codebase-architecture`:

- **Module**: cualquier cosa con interfaz e implementación.
- **Interface**: todo lo que un llamador debe saber (tipos, invariantes, orden,
  errores, configuración).
- **Seam**: lugar donde vive una interfaz y se puede cambiar comportamiento sin
  editar ahí.
- **Adapter**: implementación concreta de una interfaz en un seam.
- **Depth**: comportamiento tras una interfaz pequeña.
- **Locality**: cambio y conocimiento concentrados en un lugar.

## Relaciones

- Un **Guide** tiene muchas observaciones **off-target**.
- Un **Split** agrupa observaciones por **Guide**, nunca al revés.
- Un **Run** evalúa un **C0** o **C1** sobre un **Split** y uno o más ataques.
- Un **C1** deriva de un **C0** y conserva su interfaz.
