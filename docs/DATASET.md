# Dataset card — CIRCLE-Seq

> **Estado:** extracto real ingerido el 2026-12-18; la clase negativa se deriva
> por política (ADR-0020) dentro de cada partición (ADR-0021).
> No se incluyen secuencias biológicas en este documento ni en el repositorio.
> El protocolo activo es 80/10/10 agrupado por secuencia única de guía,
> condicionado a una fuente ampliada; la partición de 2026-12-18 no cumple el
> contrato v2 y no se usa (T-112).

## Versión y procedencia

| Campo | Valor |
|---|---|
| Versión del dataset | `tsai2017-table2-2026-12-18` |
| Fuente primaria | Tsai et al. (2017), Supplementary Table 2: “List of all CIRCLE-seq detected off-target sites” (XLSX) |
| URL de la tabla | `https://static-content.springer.com/esm/art%3A10.1038%2Fnmeth.4278/MediaObjects/41592_2017_BFnmeth4278_MOESM79_ESM.xlsx` |
| DOI del artículo | `10.1038/nmeth.4278` |
| Fuente curada prevista | NAR 2020, `10.1093/nar/gkaa930` (3905 sitios, 16 gRNAs); descarga pendiente |
| Lecturas crudas | NCBI SRA `SRP103697` (no usadas) |
| Software de análisis | `github.com/tsailabSJ/circleseq` (AGPL-3.0, no usado) |
| SHA-256 del extracto normalizado | `52f7064a9cd66336d6d411d6cc2e27be70203d622f9a81ff3b06cd0613608948` |
| Registros | 5549 sitios off-target únicos (1804 pares duplicados colapsados) |
| Guías / cromosomas | 19 `guide_id` = **11 secuencias de guía únicas** (réplicas por línea celular) · 23 cromosomas |
| Etiquetas | La fuente solo trae positivos (`label=1`); los negativos son derivados (ADR-0020) |
| Licencia | Sin licencia explícita declarada por la fuente; uso académico |
| Fecha de congelación | 2026-12-18 |

El manifiesto del run registra `dataset_version` y los hashes de datos y splits;
un resultado sin esas huellas no se considera reproducible.

## Motivación

Medir la robustez adversarial de predictores off-target de CRISPR-Cas9 con datos
públicos de corte empírico, en un entorno preclínico e in silico.

## Composición

- Unidad de agrupación: `guide_id` (guía de 20 nt).
- Registros: guía alineada con el sitio target, etiqueta binaria de actividad
  off-target (`1`) o negativo (`0`), cromosoma, posición, hebra, mismatches,
  tipo de bulge y ensayo de origen.
- No se documentan personas ni identificadores directos; el dato es genómico.
- **Extracto real:** 5549 sitios detectados (positivos) de 19 `guide_id`
  (11 secuencias únicas); 144 con
  bulge DNA y el resto sin gap. La PAM NGG se recorta y no forma parte del
  protospacer de 20 nt.
- **Mock** (`data/raw/circle_seq_mock/`): generado de forma determinista para
  pruebas de integración; carece de validez biológica.

## Proceso de recolección

Tabla suplementaria pública del ensayo CIRCLE-Seq en células HEK293, U2OS y
K562 (Tsai et al., 2017). Las lecturas crudas viven en SRA `SRP103697`; aquí se
usa la tabla de sitios ya llamados, no el alineamiento crudo. No hay datos de
pacientes ni identificadores.

## Clase negativa (derivada)

La fuente solo aporta sitios detectados (positivos). La clase negativa es
derivada según ADR-0020 (`cross_guide`: secuencia de otro sitio mutada ≥ 2 bases,
coordenadas del donante, semilla registrada). `label=0` significa "negativo
derivado", no "no cortable demostrado". Cuando exista genoma de referencia se
sustituirá por sitios genómicos reales no detectados.

## Protocolo de partición

- **Primario:** 80/10/10 agrupado por **secuencia única de guía** (y homología
  ≥ 0.8), con al menos 2 grupos en `val` y 2 en `test`. `guide_id` es
  procedencia (réplicas por línea celular), no unidad de independencia.
- **Secundario:** K=5 folds agrupados sobre el split de desarrollo, para
  robustez; no es el criterio de aceptación.
- **Gate:** si no hay ≥2 grupos en `val`/`test`, ambas clases tras derivar
  negativos, sin fugas de `guide_seq`/targets y con IDs únicos, no se escriben
  splits ni folds. `scripts/01_prepare_data.py --check` lo reporta sin escribir.

### Partición de 2026-12-18 (histórica, no válida con el contrato v2)

Con la política `cross_guide` (ratio 1:1, semilla 42) y agrupación por homología
(0.8) se generó 8480/1064/1554 sobre 19 `guide_id` (11 secuencias únicas), con
una sola guía en `test` y tolerancia 0.538. Esa partición **no satisface** el
requisito de ≥2 grupos en `val`/`test` ni el contrato v2 actual; `load_splits`
rechaza su manifiesto (`schema_version=1`). No se usa ni se cita como resultado.
La regeneración válida requiere la fuente ampliada (T-112).

## Preprocesamiento

Validación de esquema, alfabeto `ACGT-`, guía de 20 bases sin gaps, coherencia de
`mismatches`, deduplicación por par `(guide_seq, target_seq)` conservando la
primera aparición en el orden del archivo (7353 filas → 5549; decisión
arbitraria pero determinista), derivación de negativos **por partición** tras
asignar guías (ADR-0020, ADR-0021), y splits guía/clúster-disjuntos con holdout
cromosómico opcional (ADR-0008, ADR-0017).

La tolerancia de ratios es `max(split_tolerance, largest_share)` porque los
grupos son indivisibles; un grupo con ≥ 50 % de los registros rechaza el
holdout salvo `relaxed_split_tolerance` explícito. Con 11 grupos el protocolo
80/10/10 deja una sola guía en test, por lo que la validación cruzada agrupada
sobre el split de desarrollo es el protocolo primario.

## Usos previstos

- Investigación preclínica en robustez adversarial y calibración.
- Reproducción académica del pipeline.

## Usos fuera de alcance

- Diagnóstico, uso clínico o decisiones sobre pacientes.
- Diseño de protocolos de síntesis o generación de secuencias manipulables.

## Sesgos conocidos

- Sesgo de composición del ensayo y del genoma de referencia.
- Desbalance entre positivos y negativos.
- Posible homología entre guías; se controla con agrupación (ADR-0017).

## Distribución y mantenimiento

Los datos crudos no se versionan en el repositorio (`data/` está ignorado). Los
hashes y manifiestos sí son la evidencia de procedencia. Responsable de
actualización: `[PENDIENTE: responsable]`.
