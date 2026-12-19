# DPIA — Evaluación de impacto en protección de datos (plantilla)

> **Estado:** plantilla. **No es una DPIA aprobada ni firmada.** Los campos
> marcados `[PENDIENTE: ...]` requieren decisión y firma del responsable.

## 1. Responsable

- Responsable del tratamiento: **González Flores Jorge Emiliano (autor)**.
- Encargados: ninguno declarado.
- Fecha de revisión: 2026-12-18.
- Revisión institucional: `[PENDIENTE: ITI / asesor]`.

## 2. Descripción del tratamiento

Entrenamiento y evaluación de un modelo de predicción off-target sobre datos
genómicos públicos o mutagenizados, con registro de hashes y sin almacenar
secuencias crudas en el ledger.

## 3. Categorías de datos

- Datos genómicos: categoría especial (GDPR art. 9; LFPDPPP).
- Datos públicos de CIRCLE-Seq; sin identificadores directos.
- Metadatos: hashes, versión del modelo, flags de decisión.

## 4. Base legal y finalidad

`[PENDIENTE: base legal y finalidad declarada]`. Uso previsto: investigación
académica preclínica.

## 5. Necesidad y proporcionalidad

- Minimización: solo se persisten hashes y métricas.
- Seudonimización: hashes con clave (HMAC-SHA-256).
- Limitación de conservación: `[PENDIENTE: política de retención]`.

## 6. Riesgos identificados

| Riesgo | Probabilidad | Impacto | Medida |
|---|---|---|---|
| Reidentificación por metadatos genómicos | `[PENDIENTE]` | Alto | Minimización y acceso restringido |
| Exposición del ledger | `[PENDIENTE]` | Alto | Hashes con clave y borrado criptográfico |
| Uso de doble uso | `[PENDIENTE]` | Alto | Revisión humana y restricción de salidas |
| Fuga en logs o artefactos | `[PENDIENTE]` | Medio | Scrubbing y write-once |

## 7. Medidas previstas

- Control de acceso, cifrado en tránsito y reposo.
- Ledger sin secuencias crudas.
- Revisión humana obligatoria.
- No se generan secuencias biológicas manipulables ni protocolos de síntesis.

## 8. Conclusión

`[PENDIENTE: clasificación y responsable]`. Esta plantilla no sustituye la
evaluación formal ni la firma del responsable.

## 9. Firma

| Rol | Nombre | Estado |
|---|---|---|
| Responsable del tratamiento (autor) | González Flores Jorge Emiliano | **Aceptada**, 2026-12-18 |
| Revisión institucional / legal | `[PENDIENTE: ITI]` | Pendiente |

Limitación declarada: si el tratamiento se realiza con medios o bajo la
dirección de la institución, la figura legal de responsable puede recaer en
ella. Esta firma del autor no sustituye esa revisión ni la afirmación de
conformidad.
