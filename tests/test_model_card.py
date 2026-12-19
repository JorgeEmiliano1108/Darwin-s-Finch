"""Contract tests for the model card generator (T-601)."""

from __future__ import annotations

import pytest

from darwin_ann.model_card import render_model_card


def _manifest(**overrides: object) -> dict[str, object]:
    manifest: dict[str, object] = {
        "exp_id": "EXP-TEST-001",
        "status": "success",
        "model_id": "zhihan1996/DNABERT-2-117M",
        "model_revision": "a" * 40,
        "seed": 42,
        "config": {
            "model": {"freeze_embeddings": False},
            "data": {"synthetic": True},
            "training": {"optimizer": "adamw", "lr": 0.0003},
        },
        "environment": {
            "git_sha": "b" * 40,
            "python_version": "3.12.16",
            "torch_version": "2.15.0",
            "requirements_lock_sha256": "c" * 64,
        },
        "data": {
            "splits_dir": "data/splits_mock",
            "processed_path": "data/processed/circle_seq_mock.parquet",
            "processed_sha256": "d" * 64,
            "splits_manifest_sha256": "e" * 64,
            "split_sha256": {"train": "1" * 64, "val": "2" * 64, "test": "3" * 64},
        },
        "training": {"epochs_requested": 1, "epochs_run": 1, "device": "cpu"},
        "weights": {"path": "models/c0/EXP-TEST-001", "sha256": "f" * 64},
        "metrics": {"auc": 0.38, "accuracy": 0.4, "loss": 0.7, "n_examples": 20},
    }
    manifest.update(overrides)
    return manifest


def test_model_card_contains_every_required_section() -> None:
    card = render_model_card(manifest=_manifest())

    for section in (
        "## 1. Identidad",
        "## 2. Uso previsto",
        "## 3. Fuera de alcance",
        "## 4. Datos",
        "## 5. Entrenamiento",
        "## 6. Métricas de evaluación",
        "## 7. Limitaciones",
        "## 8. Consideraciones éticas y de privacidad",
        "## 9. Estado regulatorio",
        "## 10. Reproducibilidad",
    ):
        assert section in card


def test_model_card_is_deterministic() -> None:
    first = render_model_card(manifest=_manifest())
    second = render_model_card(manifest=_manifest())

    assert first == second


def test_model_card_writes_not_available_instead_of_inventing_values() -> None:
    manifest = _manifest()
    manifest.pop("metrics")
    manifest.pop("model_revision")

    card = render_model_card(manifest=manifest)

    assert "| AUC | N/E |" in card
    assert "Revisión del modelo: N/E" in card


def test_model_card_never_claims_regulatory_conformance() -> None:
    card = render_model_card(manifest=_manifest())

    assert "no afirma conformidad" in card
    assert "cumple con" not in card.lower()
    assert "conforme a" not in card.lower()


def test_model_card_flags_synthetic_data() -> None:
    card = render_model_card(manifest=_manifest())

    assert "datos son sintéticos" in card


def test_model_card_rejects_a_manifest_without_exp_id() -> None:
    manifest = _manifest()
    manifest.pop("exp_id")

    with pytest.raises(ValueError, match="exp_id"):
        render_model_card(manifest=manifest)


def test_model_card_uses_explicit_metrics_over_the_manifest() -> None:
    card = render_model_card(
        manifest=_manifest(),
        metrics={"auc": 0.91, "accuracy": 0.85, "loss": 0.2, "n_examples": 100},
    )

    assert "| AUC | 0.9100 |" in card
    assert "| Ejemplos | 100 |" in card
