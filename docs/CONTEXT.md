# CONTEXT — Glosario de dominio

Vocabulario compartido por código, tests, documentos y agentes. Si un término no
está aquí, se discute antes de introducirlo.

## Convención de idioma

- Código, identificadores, docstrings y ADRs: **inglés**.
- Documentación de usuario (`README`, `ARCHITECTURE`, `STATUS`, este glosario):
  **español**.
- Mensajes de error de usuario: **español**.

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
Ensayo de secuenciación que origina el dataset. Es el único `source_assay`
aceptado en Fase 1.

## Modelos y ataques

**C0**
Clasificador binario DNABERT-2-117M afinado sobre CIRCLE-Seq. Es el modelo base.

**C1**
C0 transformado por pruning estructural y diversidad sináptica. Debe conservar
la interfaz de clasificación de C0.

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
especiales y una identidad estable para la caché. Adaptadores:
`ACGTTokenSpace` (mock) y `HFTokenSpace` (DNABERT-2). Ver ADR-0010.

**FGSM**
Token FGSM no dirigido en un solo paso: se puntúa cada sustitución `ACGT` por su
efecto de primer orden y se aplican las `k` mejores posiciones. `k` se calcula
sobre posiciones elegibles (`attention_mask=1` y token candidato).

**PGD**
Token PGD nativo e iterativo sobre el mismo `TokenSpace`: repite el paso de
FGSM desde la secuencia adversarial actual y proyecta a la bola L0 alrededor de
la secuencia limpia. No delega en GenoArmory. Ver ADR-0010.

**Adversarial cache**
Artefacto write-once en `results/adversarial/{cache_key}.pt` más un sidecar
`.json` con su SHA-256. La clave cubre modelo, split, token space, longitud,
ataque, epsilon, iteraciones y semilla; no incluye `exp_id`.

**ASR (Attack Success Rate)**
`|{i: clean_preds[i] == labels[i] and adv_preds[i] != labels[i]}|` dividido entre
los aciertos limpios. Sin aciertos limpios, el run es inválido.

**Delta AUC**
`Clean AUC - Adv AUC`.

## Datos y ejecución

**Split**
Partición `train`/`val`/`test` con `guide_id` disjuntos. Ratios objetivo
80/10/10 por registros, estratificados por `label`. Ver ADR-0008.

**Run / `exp_id`**
Una ejecución identificada por `exp_id` (p. ej. `EXP-MOCK-001`). Es write-once:
nunca se sobrescribe. Manifiesto en `results/runs/{exp_id}/run_manifest.json`;
pesos en `models/{modelo}/{exp_id}/`. Ver ADR-0009.

**Manifiesto**
`RunManifest`: procedencia completa de un run (git SHA, versiones, revisión HF,
hashes de datos/splits, semilla y configuración resuelta).

**Mock**
Adaptador local diminuto de DNABERT-2 (`use_mock: true`) con la misma interfaz
de clasificación. Permite tests y el pipeline e2e sin red ni GPU.

**Synthetic dataset**
Dataset CIRCLE-Seq generado de forma determinista para el modo mock. Se escribe
en `data/raw/circle_seq/` con `write_once` y se ingesta por el mismo camino que
los datos reales.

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
