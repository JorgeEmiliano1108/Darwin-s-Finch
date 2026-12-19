# Model Card — Darwin-Finch (EXP-MOCK-001)

> **Generado por `scripts/07_model_card.py`; no editar a mano.** Se regenera desde el manifiesto del run con `uv run python scripts/07_model_card.py --run <run_manifest.json>`. Los campos sin evidencia se escriben como `N/E`; no se extrapolan valores.

## 1. Identidad

- Proyecto: Darwin-Finch
- Experimento: EXP-MOCK-001
- Estado del run: success
- Modelo base: zhihan1996/DNABERT-2-117M
- Revisión del modelo: 7bce263b15377fc15361f52cfab88f8b586abda0
- Semilla: 42

## 2. Uso previsto

Priorización in silico de gRNA para investigación preclínica en edición génica con revisión humana obligatoria.

## 3. Fuera de alcance

Uso clínico, diagnóstico, decisiones autónomas sobre pacientes, diseño de protocolos de síntesis y cualquier aplicación que exija validación experimental humana o regulatoria.

## 4. Datos

- Directorio de splits: data/splits_mock
- Datos procesados: data/processed/circle_seq_mock.parquet
- SHA-256 de datos procesados: f4fd298d870171bb5be43d57e1a4ec6d745301f733b24997d9be3ddd94689fbb
- Manifiesto de splits: 2e74c9c53bff2a130382e61ac10fb12f646614874110a94e41c52ce961c43013
- Conjunto sintético: True
- SHA-256 split `test`: e098b0679580bfb2585df617a9014dec10a0d2087a03c3ec98fe6c325dd391c0
- SHA-256 split `train`: 62520dad542e2850fb296ea49119f01e9f9f7e561628c4c86ec0b37068b25307
- SHA-256 split `val`: 681b4e44ae73265ec10106c73159145a07c356d6756a2f9e2062d3009cd50c65

## 5. Entrenamiento

- Optimizador: adamw
- Tasa de aprendizaje: 0.001
- Épocas solicitadas / ejecutadas: 1 / 1
- Dispositivo: cuda
- Backbone congelado: False
- Modelo mock: True

## 6. Métricas de evaluación

| Métrica | Valor |
|---|---|
| AUC | 0.3802 |
| Exactitud | 0.4000 |
| Pérdida | 0.6995 |
| Ejemplos | 20 |
| Tasa de positivos | 0.4000 |
| Split evaluado | test |

## 7. Limitaciones

- Los datos son sintéticos y no tienen validez biológica; las métricas describen solo la integración del pipeline.
- Una model card no sustituye la validación experimental ni la revisión por pares.
- La calibración, la robustez adversarial y las ablaciones se reportan en el protocolo estadístico, no aquí.

## 8. Consideraciones éticas y de privacidad

- Datos genómicos tratados como categoría especial; minimización, hashes y borrado criptográfico documentados en la DPIA.
- Uso de doble uso restringido: no se generan secuencias biológicas manipulables ni protocolos de síntesis.
- Revisión humana obligatoria antes de cualquier uso derivado.

## 9. Estado regulatorio

Esta model card no afirma conformidad con MDR, EU AI Act ni IEC 62304. Documenta evidencia técnica y brechas para una evaluación formal futura.

## 10. Reproducibilidad

- Commit: 31551e6525c3f2e636a3dd443e969cdf4026d14f
- Python: 3.12.16
- PyTorch: 2.15.0+cu132
- SHA-256 del lock: 0b0fba3f82a7e291b98aabd0790945dfab71b6f10b09924a2b4ad6392262abd9
- Ruta de pesos: models/c0/EXP-MOCK-001
- SHA-256 de pesos: 651c29857285e28a74c225f71da5f4d4482829212f7e46fa2b53c7e601e55cbd
