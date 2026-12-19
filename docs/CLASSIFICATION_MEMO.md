# Memo de clasificación regulatoria (gap assessment)

> **No afirma conformidad.** Es un análisis preliminar de clasificación y
> brechas. Cualquier conclusión requiere revisión legal y evidencia de
> verificación. `[PENDIENTE: revisión legal]`

## 1. Preguntas de clasificación

1. ¿Es un producto sanitario conforme a MDR (UE) 2017/745?
2. ¿Es IA de alto riesgo conforme al EU AI Act (UE) 2024/1689?
3. ¿Aplica IEC 62304 como ciclo de vida de software sanitario?
4. ¿Aplica ISO 14971 para gestión de riesgos?

## 2. Uso previsto

Priorización in silico de gRNA para investigación preclínica, con revisión
humana obligatoria. No diagnóstico, no uso clínico, no decisiones autónomas.

## 3. Análisis MDR

- Clasificación propuesta: `[PENDIENTE: clase B/C]`.
- Justificación: `[PENDIENTE]`.
- Brecha principal: no hay validación clínica ni sistema de gestión de calidad
  certificado.

## 4. Análisis EU AI Act

- Anexo aplicable: `[PENDIENTE]`.
- Riesgo propuesto: `[PENDIENTE]`.
- Brecha principal: no hay sistema de gestión de riesgos de IA aprobado ni
  evaluación de conformidad.

## 5. Análisis IEC 62304 / ISO 14971

| Requisito | Evidencia actual | Estado |
|---|---|---|
| Planificación del ciclo de vida | `docs/STATUS.md`, CI | Parcial |
| Gestión de requisitos | `ARCHITECTURE.md`, tests | Parcial |
| Gestión de riesgos | Matriz 7.2, `SECURITY.md` | Parcial |
| Evaluación de riesgo del producto | `[PENDIENTE]` | Brecha |
| Validación clínica | No aplica / ausente | Brecha |

## 6. Conclusión preliminar

`[PENDIENTE: clasificación y responsable]`. El sistema es preclínico e in
silico; cualquier uso distinto exige nueva evaluación. Esta tesis no afirma
conformidad con MDR, EU AI Act ni IEC 62304.
