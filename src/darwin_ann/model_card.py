"""Deterministic model card rendering from a run manifest (T-601)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

NOT_AVAILABLE = "N/E"

INTENDED_USE = (
    "Priorización in silico de gRNA para investigación preclínica en edición génica "
    "con revisión humana obligatoria."
)

OUT_OF_SCOPE = (
    "Uso clínico, diagnóstico, decisiones autónomas sobre pacientes, diseño de "
    "protocolos de síntesis y cualquier aplicación que exija validación experimental "
    "humana o regulatoria."
)

REGULATORY_STATEMENT = (
    "Esta model card no afirma conformidad con MDR, EU AI Act ni IEC 62304. "
    "Documenta evidencia técnica y brechas para una evaluación formal futura."
)


def render_model_card(
    *,
    manifest: Mapping[str, Any],
    metrics: Mapping[str, Any] | None = None,
    project: str = "Darwin-Finch",
) -> str:
    """Render a deterministic model card from a run manifest.

    Missing fields are written as ``N/E`` instead of being invented. The output
    contains no timestamp, so the same manifest always renders the same card.
    """

    exp_id = manifest.get("exp_id")
    if not isinstance(exp_id, str) or not exp_id.strip():
        raise ValueError("El manifiesto debe declarar un exp_id no vacío")

    config = _mapping(manifest.get("config"))
    model_config = _mapping(config.get("model"))
    data_config = _mapping(config.get("data"))
    training_config = _mapping(config.get("training"))
    environment = _mapping(manifest.get("environment"))
    data = _mapping(manifest.get("data"))
    weights = _mapping(manifest.get("weights"))
    values = _mapping(metrics if metrics is not None else manifest.get("metrics"))

    lines: list[str] = [
        f"# Model Card — {project} ({exp_id})",
        "",
        "> Generada automáticamente desde el manifiesto del run. Los campos sin "
        f"evidencia se escriben como `{NOT_AVAILABLE}`; no se extrapolan valores.",
        "",
        "## 1. Identidad",
        "",
        f"- Proyecto: {project}",
        f"- Experimento: {exp_id}",
        f"- Estado del run: {_value(manifest, 'status')}",
        f"- Modelo base: {_value(manifest, 'model_id')}",
        f"- Revisión del modelo: {_value(manifest, 'model_revision')}",
        f"- Semilla: {_value(manifest, 'seed')}",
        "",
        "## 2. Uso previsto",
        "",
        INTENDED_USE,
        "",
        "## 3. Fuera de alcance",
        "",
        OUT_OF_SCOPE,
        "",
        "## 4. Datos",
        "",
        f"- Directorio de splits: {_value(data, 'splits_dir')}",
        f"- Datos procesados: {_value(data, 'processed_path')}",
        f"- SHA-256 de datos procesados: {_value(data, 'processed_sha256')}",
        f"- Manifiesto de splits: {_value(data, 'splits_manifest_sha256')}",
        f"- Conjunto sintético: {_value(data_config, 'synthetic')}",
    ]
    split_hashes = _mapping(data.get("split_sha256"))
    if split_hashes:
        lines.extend(
            f"- SHA-256 split `{name}`: {split_hashes[name]}" for name in sorted(split_hashes)
        )
    else:
        lines.append(f"- SHA-256 por split: {NOT_AVAILABLE}")

    lines.extend(
        [
            "",
            "## 5. Entrenamiento",
            "",
            f"- Optimizador: {_value(training_config, 'optimizer')}",
            f"- Tasa de aprendizaje: {_value(training_config, 'lr')}",
            f"- Épocas solicitadas / ejecutadas: "
            f"{_value(manifest.get('training'), 'epochs_requested')} / "
            f"{_value(manifest.get('training'), 'epochs_run')}",
            f"- Dispositivo: {_value(manifest.get('training'), 'device')}",
            f"- Backbone congelado: {_value(model_config, 'freeze_embeddings')}",
            f"- Modelo mock: {_value(model_config, 'use_mock')}",
            "",
            "## 6. Métricas de evaluación",
            "",
            "| Métrica | Valor |",
            "|---|---|",
            f"| AUC | {_metric(values, 'auc')} |",
            f"| Exactitud | {_metric(values, 'accuracy')} |",
            f"| Pérdida | {_metric(values, 'loss')} |",
            f"| Ejemplos | {_metric(values, 'n_examples')} |",
            f"| Tasa de positivos | {_metric(values, 'positive_rate')} |",
            f"| Split evaluado | {_value(values, 'split')} |",
            "",
            "## 7. Limitaciones",
            "",
        ]
    )
    limitations = []
    if data_config.get("synthetic") is True:
        limitations.append(
            "Los datos son sintéticos y no tienen validez biológica; las métricas "
            "describen solo la integración del pipeline."
        )
    limitations.extend(
        [
            "Una model card no sustituye la validación experimental ni la revisión por pares.",
            "La calibración, la robustez adversarial y las ablaciones se reportan en el "
            "protocolo estadístico, no aquí.",
        ]
    )
    lines.extend(f"- {item}" for item in limitations)

    lines.extend(
        [
            "",
            "## 8. Consideraciones éticas y de privacidad",
            "",
            "- Datos genómicos tratados como categoría especial; minimización, hashes y "
            "borrado criptográfico documentados en la DPIA.",
            "- Uso de doble uso restringido: no se generan secuencias biológicas "
            "manipulables ni protocolos de síntesis.",
            "- Revisión humana obligatoria antes de cualquier uso derivado.",
            "",
            "## 9. Estado regulatorio",
            "",
            REGULATORY_STATEMENT,
            "",
            "## 10. Reproducibilidad",
            "",
            f"- Commit: {_value(environment, 'git_sha')}",
            f"- Python: {_value(environment, 'python_version')}",
            f"- PyTorch: {_value(environment, 'torch_version')}",
            f"- SHA-256 del lock: {_value(environment, 'requirements_lock_sha256')}",
            f"- Ruta de pesos: {_value(weights, 'path')}",
            f"- SHA-256 de pesos: {_value(weights, 'sha256')}",
            "",
        ]
    )
    return "\n".join(lines)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _value(source: Any, key: str) -> str:
    if not isinstance(source, Mapping):
        return NOT_AVAILABLE
    value = source.get(key)
    if value is None or value == "":
        return NOT_AVAILABLE
    return str(value)


def _metric(source: Mapping[str, Any], key: str) -> str:
    value = source.get(key)
    if value is None:
        return NOT_AVAILABLE
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.4f}"
