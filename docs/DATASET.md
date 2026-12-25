# Dataset card — off-target CRISPR benchmark

> **Estado:** extracto real del benchmark NAR 2020 ingerido el 2026-12-19 y
> partición primaria 80/10/10 escrita con el contrato v2 (12/2/2 grupos). El
> extracto CIRCLE-Seq de Tsai et al. (2017) se conserva como validación
> cruzada. No se incluyen secuencias biológicas en este documento ni en el
> repositorio. Ver ADR-0023 para la procedencia multi-ensayo.

## Versión y procedencia

| Campo | Valor |
|---|---|
| Versión del dataset | `yan2020-benchmark-2020-11-02` |
| Fuente primaria | Yan, Xue, Chuai, Gao, Zhang & Liu (2020), *Benchmarking and integrating genome-wide CRISPR off-target detection and prediction*, Nucleic Acids Research 48(20):11370–11379 |
| DOI / acceso | `10.1093/nar/gkaa930` · PMC7672467 |
| Suplemento | `gkaa930_supplemental_files.zip`, 37 715 424 bytes |
| SHA-256 del suplemento | `a25e959b37d21f790d290825ab19482bbdbc5759d8e925d4e54741b56dfeaf1e` |
| Tabla usada | Supplementary Table 6 (test set), 88 986 filas |
| SHA-256 de la tabla | `c16498a65e19d6421b8ddfd9a61c73ff268f11104a4a8d1eb5cb18444b9e5b6a` |
| Licencia | Creative Commons Attribution 4.0 (CC BY 4.0) |
| Código de los autores | `github.com/bm2-lab/iGWOS` |
| Fuente de validación cruzada | Tsai et al. (2017), Supplementary Table 2, CIRCLE-Seq (`10.1038/nmeth.4278`) |
| Lecturas crudas | NCBI SRA `SRP103697` (Tsai; no usadas) |
| Registros normalizados | 67 882 pares únicos (16 `guide_seq`, 19 `guide_id`, 24 cromosomas, 189 positivos) |
| Tras cuarentena de targets | 67 687 registros (188 positivos) |
| Partición primaria | 80/10/10 agrupada: 54 317 / 6 848 / 6 710 registros · grupos 12/2/2 |
| Fecha de congelación | 2026-12-19 |

El manifiesto del run registra `dataset_version` y los hashes de datos y
splits; un resultado sin esas huellas no se considera reproducible.

## Motivación

Medir la robustez adversarial de predictores off-target de CRISPR-Cas9 con
datos públicos de corte empírico y un benchmark curado, en un entorno
preclínico e in silico.

## Composición

- Unidad de agrupación: secuencia única de guía (`guide_seq`, 20 nt).
  `guide_id` es procedencia (guía + líneas celulares), nunca unidad de
  independencia.
- Registros: guía, sitio target, etiqueta binaria, cromosoma, posición, hebra,
  mismatches, tipo de bulge y ensayo de origen.
- No se documentan personas ni identificadores directos; el dato es genómico.
- **Benchmark NAR 2020:** 16 guías únicas en HEK293, HeLa y K562, con
  positivos y negativos. `source_assay` se registra como `Yan2020-benchmark`
  porque el conjunto agrega CIRCLE-seq, Digenome-seq, SITE-Seq, GUIDE-seq,
  HTGTS, BLESS, IDLV, PEM-seq y DISCOVER-Seq (Tabla 1 del suplemento).
- **Validación cruzada Tsai 2017:** 5 549 sitios detectados por CIRCLE-Seq de
  19 `guide_id` (11 secuencias únicas), solo positivos. La PAM NGG se recorta
  y no forma parte del protospacer de 20 nt.
- **Ingesta de pipeline real (GSE228569):** `GSM7124235_CIRCLEseq_175_identified_matched.txt.gz`,
  salida de `tsailabSJ/circleseq` (PMID 37400614). Normaliza a 670 pares
  únicos de 683 filas, 1 secuencia de guía y solo positivos (`split_ready=false`);
  sirve para validar la ingesta real, no la generalización del modelo (ADR-0028).
- **Sintético** (`data/raw/circle_seq_synthetic/`): generado de forma
  determinista para pruebas de integración; carece de validez biológica.

## Proceso de recolección

Se descargó el suplemento publicado por los autores (acceso abierto en PMC) y
se extrajo la Tabla 6, que es el conjunto de evaluación del modelo de ensemble.
Cada fila trae una guía de 23 nt (20 nt de protospacer + PAM), un sitio
off-target de 23 nt, coordenadas y etiqueta. El extracto Tsai se descarga de la
tabla suplementaria de *Nature Methods*; sus lecturas crudas viven en SRA
`SRP103697` y no se usan aquí.

## Normalización

- Se recorta la PAM: ambas secuencias pasan de 23 a 20 nt.
- `mismatches` se recalcula desde las secuencias; no se confía en la columna
  publicada.
- Los pares `(guide_seq, target_seq)` repetidos se colapsan: un positivo en
  cualquier línea celular prevalece, `guide_id` conserva todas las líneas y se
  guarda la primera coordenada en orden determinista. En la tabla original hay
  72 pares con etiqueta contradictoria y 3 383 pares en más de un locus.
- El manifiesto de caché y los artefactos son write-once; la fuente cruda
  nunca se modifica.

## Clase negativa

El benchmark ya trae etiquetas `label=0`: sitios explorados que no se
detectaron como cortados en el ensayo correspondiente. **No son negativos
demostrados**, solo "no detectados". Además, la política `cross_guide`
(ADR-0020) deriva negativos por partición tras asignar guías, con semilla
registrada. En ambos casos `label=0` significa "negativo observado o derivado",
nunca "no cortable demostrado".

## Cuarentena de targets

La agrupación por guía deja targets casi duplicados entre particiones. Antes de
particionar se elimina todo target que participa en un par casi duplicado
(identidad ≥ 0.9) entre guías distintas, mediante
`quarantine_cross_guide_targets`:

- 131 pares entre guías distintas.
- 161 targets únicos.
- 195 registros retirados de 67 882 (1 positivo incluido).

El manifiesto `data/raw/nar2020/target_quarantine.json` (ignorado por git)
registra cada target retirado. La fuente cruda queda intacta y la operación es
determinista y repetible. Tras la cuarentena no quedan conflictos entre guías a
identidad 0.9.

## Protocolo de partición

- **Primario:** 80/10/10 agrupado por **secuencia única de guía** y homología
  ≥ 0.8, con al menos 2 grupos en `val` y 2 en `test`. La partición real
  2026-12-19 es 12/2/2 grupos con ambas clases en cada partición.
- **Secundario:** K-fold agrupado sobre el split de desarrollo. **K=5 no es
  factible** con 16 grupos y `min_holdout_groups=2`; K=4 sí. Se registra la
  limitación en lugar de relajar el gate.
- **Gate:** `scripts/01_prepare_data.py --check` debe devolver `exit 0` con
  ≥2 grupos en `val`/`test`, ambas clases, sin fugas de `guide_seq`/targets y
  con IDs únicos. La partición de 2026-12-18 (8480/1064/1554 sobre 11 guías,
  una guía en test, tolerancia 0.538) **no cumple** el contrato v2, se
  conserva en `data/legacy/` y no se usa ni se cita como resultado.

## Preprocesamiento

Validación de esquema, alfabeto `ACGT-`, guía de 20 bases sin gaps, coherencia de
`mismatches`, deduplicación por par `(guide_seq, target_seq)`, cuarentena de
targets, derivación de negativos **por partición** tras asignar guías (ADR-0020,
ADR-0021) y splits guía/clúster-disjuntos con holdout cromosómico opcional
(ADR-0008, ADR-0017).

La tolerancia de ratios es `max(split_tolerance, largest_share)` porque los
grupos son indivisibles; un grupo con ≥ 50 % de los registros rechaza el
holdout salvo `relaxed_split_tolerance` explícito.

## Usos previstos

- Investigación preclínica en robustez adversarial y calibración.
- Reproducción académica del pipeline.

## Usos fuera de alcance

- Diagnóstico, uso clínico o decisiones sobre pacientes.
- Diseño de protocolos de síntesis o generación de secuencias manipulables.

## Sesgos conocidos

- Fuerte desbalance de clases: 188 positivos frente a 67 499 negativos. La
  exactitud es engañosa; se reportan AUC, AUPRC, ECE, recall@FPR y ASR.
- El benchmark agrega ensayos con sensibilidades distintas; la etiqueta no es
  comparable entre técnicas.
- Sesgo de composición del ensayo y del genoma de referencia (hg19/hg38 según
  la técnica).
- Posible homología entre guías; se controla con agrupación (ADR-0017).

## Distribución y mantenimiento

Los datos crudos no se versionan en el repositorio (`data/` está ignorado). Los
hashes, manifiestos y este documento sí son la evidencia de procedencia.
Responsable de actualización: `[PENDIENTE: responsable]`.
