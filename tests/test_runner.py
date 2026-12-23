"""Contract tests for the multi-seed runner (T-404)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from darwin_ann.config import load_config
from darwin_ann.runner import (
    BudgetExceededError,
    ConditionPlan,
    TrialRecord,
    TrialSpec,
    aggregate_records,
    build_trial_matrix,
    load_trial_metrics,
    normalize_run_metrics,
    parse_condition_plan,
    run_matrix,
    select_trial_metrics,
    trial_config_payload,
    trial_pipeline_payloads,
)


def test_build_trial_matrix_is_the_sorted_cartesian_product() -> None:
    specs = build_trial_matrix(["C1", "C0"], [2, 1], [0])

    assert [spec.trial_id for spec in specs] == [
        "C0-S01-F00",
        "C0-S02-F00",
        "C1-S01-F00",
        "C1-S02-F00",
    ]
    assert len(specs) == 4


def test_build_trial_matrix_rejects_duplicates_and_empty_inputs() -> None:
    with pytest.raises(ValueError, match="duplicados"):
        build_trial_matrix(["C0", "C0"], [1], [0])
    with pytest.raises(ValueError, match="seed"):
        build_trial_matrix(["C0"], [], [0])
    with pytest.raises(ValueError, match="condition inválida"):
        build_trial_matrix(["C 0"], [1], [0])


def test_trial_spec_validates_values() -> None:
    with pytest.raises(ValueError, match="seed"):
        TrialSpec("C0", -1, 0)
    with pytest.raises(ValueError, match="condition"):
        TrialSpec("", 0, 0)
    with pytest.raises(ValueError, match="fold"):
        TrialSpec("C0", 0, -1)


def test_trial_record_rejects_invalid_metrics() -> None:
    spec = TrialSpec("C0", 1, 0)
    with pytest.raises(ValueError, match="metrics"):
        TrialRecord(spec, {}, 1.0)
    with pytest.raises(ValueError, match="finita"):
        TrialRecord(spec, {"auc": float("nan")}, 1.0)
    with pytest.raises(ValueError, match="elapsed"):
        TrialRecord(spec, {"auc": 0.5}, -1.0)


def test_trial_record_reports_gpu_hours() -> None:
    record = TrialRecord(TrialSpec("C0", 1, 0), {"auc": 0.5}, 3600.0)

    assert record.gpu_hours == pytest.approx(1.0)
    assert record.to_dict()["gpu_hours"] == pytest.approx(1.0)


def test_run_matrix_executes_writes_and_aggregates(tmp_path: Path) -> None:
    specs = build_trial_matrix(["C0", "C1"], [1, 2], [0])
    times = iter([0.0, 1800.0, 1800.0, 3600.0, 3600.0, 5400.0, 5400.0, 7200.0])

    def execute(spec: TrialSpec) -> dict[str, float]:
        return {"clean_auc": 0.8 if spec.condition == "C1" else 0.7, "asr": 0.1}

    records = run_matrix(specs, execute, output_dir=tmp_path, clock=lambda: next(times))

    assert len(records) == 4
    for spec in specs:
        payload = json.loads(
            (tmp_path / "trials" / f"{spec.trial_id}.json").read_text(encoding="utf-8")
        )
        assert payload["condition"] == spec.condition
        assert payload["trial_id"] == spec.trial_id

    summary = json.loads((tmp_path / "aggregates.json").read_text(encoding="utf-8"))
    assert summary["n_trials"] == 4
    assert summary["total_gpu_hours"] == pytest.approx(2.0)
    assert len(summary["aggregates"]) == 4  # 2 condiciones x 2 métricas


def test_run_matrix_enforces_the_budget_and_keeps_evidence(tmp_path: Path) -> None:
    specs = build_trial_matrix(["C0"], [1, 2], [0])
    times = iter([0.0, 3600.0, 3600.0, 7200.0])

    with pytest.raises(BudgetExceededError):
        run_matrix(
            specs,
            lambda _: {"auc": 0.5},
            output_dir=tmp_path,
            budget_gpu_hours=1.5,
            clock=lambda: next(times),
        )

    assert (tmp_path / "trials" / "C0-S01-F00.json").exists()
    assert (tmp_path / "trials" / "C0-S02-F00.json").exists()
    assert not (tmp_path / "aggregates.json").exists()


def test_run_matrix_rejects_duplicate_trials(tmp_path: Path) -> None:
    spec = TrialSpec("C0", 1, 0)

    with pytest.raises(ValueError, match="duplicados"):
        run_matrix([spec, spec], lambda _: {"auc": 0.5}, output_dir=tmp_path)


def test_run_matrix_rejects_an_empty_matrix(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="specs"):
        run_matrix([], lambda _: {"auc": 0.5}, output_dir=tmp_path)


def _write_trial(
    directory: Path,
    spec: TrialSpec,
    metrics: dict[str, float],
    elapsed_seconds: float,
    *,
    filename_spec: TrialSpec | None = None,
) -> Path:
    target = directory / "trials" / f"{(filename_spec or spec).trial_id}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = TrialRecord(spec, metrics, elapsed_seconds).to_dict()
    target.write_text(json.dumps(payload), encoding="utf-8")
    return target


def test_run_matrix_resumes_written_trials_without_reexecuting(tmp_path: Path) -> None:
    specs = build_trial_matrix(["C0"], [1], [0, 1])
    _write_trial(tmp_path, specs[0], {"auc": 0.5}, 1800.0)
    executed: list[TrialSpec] = []
    times = iter([0.0, 600.0])

    records = run_matrix(
        specs,
        lambda spec: executed.append(spec) or {"auc": 0.6},
        output_dir=tmp_path,
        clock=lambda: next(times),
        resume=True,
    )

    assert executed == [specs[1]]
    assert [record.metrics["auc"] for record in records] == [0.5, 0.6]
    summary = json.loads((tmp_path / "aggregates.json").read_text(encoding="utf-8"))
    assert summary["total_gpu_hours"] == pytest.approx((1800.0 + 600.0) / 3600.0)
    assert summary["n_trials"] == 2


def test_run_matrix_refuses_existing_trials_without_resume(tmp_path: Path) -> None:
    spec = TrialSpec("C0", 1, 0)
    _write_trial(tmp_path, spec, {"auc": 0.5}, 10.0)
    executed: list[TrialSpec] = []

    with pytest.raises(FileExistsError, match="resume"):
        run_matrix(
            [spec],
            lambda item: executed.append(item) or {"auc": 0.6},
            output_dir=tmp_path,
        )

    assert executed == []


def test_run_matrix_resume_rejects_a_trial_from_another_spec(tmp_path: Path) -> None:
    spec = TrialSpec("C0", 1, 0)
    _write_trial(
        tmp_path,
        TrialSpec("C1", 1, 0),
        {"auc": 0.5},
        10.0,
        filename_spec=spec,
    )

    with pytest.raises(ValueError, match="no coincide"):
        run_matrix([spec], lambda _: {"auc": 0.6}, output_dir=tmp_path, resume=True)


def test_run_matrix_resume_counts_prior_hours_against_the_budget(tmp_path: Path) -> None:
    specs = build_trial_matrix(["C0"], [1], [0, 1])
    _write_trial(tmp_path, specs[0], {"auc": 0.5}, 3600.0)
    times = iter([0.0, 1800.0])

    with pytest.raises(BudgetExceededError):
        run_matrix(
            specs,
            lambda _: {"auc": 0.6},
            output_dir=tmp_path,
            budget_gpu_hours=1.2,
            clock=lambda: next(times),
            resume=True,
        )

    assert (tmp_path / "trials" / f"{specs[1].trial_id}.json").exists()


def test_aggregate_records_reports_mean_std_ci_and_cost() -> None:
    records = [
        TrialRecord(TrialSpec("C0", seed, 0), {"auc": value}, 3600.0)
        for seed, value in enumerate([0.5, 0.6, 0.7])
    ]

    results = aggregate_records(records, seed=0)

    assert len(results) == 1
    auc = results[0]
    assert auc.condition == "C0"
    assert auc.metric == "auc"
    assert auc.n == 3
    assert auc.mean == pytest.approx(0.6)
    # A single fold is a single independent unit: no between-fold spread exists.
    assert auc.std == pytest.approx(0.0)
    assert auc.ci == (pytest.approx(0.6), pytest.approx(0.6))
    assert auc.n_folds == 1
    assert auc.unit == "fold"
    assert auc.total_gpu_hours == pytest.approx(3.0)


def test_aggregate_records_uses_folds_as_the_independent_unit() -> None:
    records = [
        TrialRecord(TrialSpec("C0", seed, 0), {"auc": value}, 60.0)
        for seed, value in enumerate([0.50, 0.51, 0.52])
    ] + [
        TrialRecord(TrialSpec("C0", seed, 1), {"auc": value}, 60.0)
        for seed, value in enumerate([0.90, 0.91, 0.92])
    ]

    auc = aggregate_records(records, seed=0)[0]

    assert auc.n == 6
    assert auc.n_folds == 2
    assert auc.mean == pytest.approx((0.51 + 0.91) / 2)
    assert auc.std == pytest.approx(0.2 * 2**0.5, rel=1e-6)
    # Record-level resampling would stay near 0.71; folds span both means.
    assert auc.ci[1] - auc.ci[0] > 0.3


def test_aggregate_records_is_deterministic() -> None:
    records = [
        TrialRecord(TrialSpec("C0", seed, fold), {"auc": value}, 60.0)
        for fold in range(2)
        for seed, value in enumerate([0.5, 0.6, 0.7, 0.8])
    ]

    assert aggregate_records(records, seed=3) == aggregate_records(records, seed=3)


def test_aggregate_records_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="records"):
        aggregate_records([])


def test_trial_config_payload_is_reloadable(tmp_path: Path) -> None:
    app = load_config(Path(__file__).resolve().parents[1] / "configs" / "c0_synthetic.yaml")

    payload = trial_config_payload(
        app,
        exp_id="EXP-TRIAL-001",
        seed=7,
        splits_dir="data/splits_mock/folds/fold_0",
    )
    path = tmp_path / "trial.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")
    reloaded = load_config(path)

    assert reloaded.exp_id == "EXP-TRIAL-001"
    assert reloaded.seed == reloaded.data.seed == reloaded.training.seed == 7
    assert reloaded.training.exp_id == "EXP-TRIAL-001"
    assert reloaded.data.splits_dir == Path("data/splits_mock/folds/fold_0")


def test_trial_config_payload_keeps_the_split_seed(tmp_path: Path) -> None:
    app = load_config(Path(__file__).resolve().parents[1] / "configs" / "c0_synthetic.yaml")
    trial_seed = app.data.seed + 1

    payload = trial_config_payload(app, exp_id="EXP-TRIAL-001", seed=trial_seed)
    path = tmp_path / "trial.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")
    reloaded = load_config(path)

    assert reloaded.seed == trial_seed
    assert reloaded.data.seed == trial_seed
    assert reloaded.data.split_seed == app.data.seed


def test_trial_config_payload_rejects_a_negative_seed() -> None:
    app = load_config(Path(__file__).resolve().parents[1] / "configs" / "c0_synthetic.yaml")

    with pytest.raises(ValueError, match="seed"):
        trial_config_payload(app, exp_id="EXP-TRIAL-001", seed=-1)


def test_trial_pipeline_payloads_rewires_the_train_attack_c1_chain() -> None:
    configs = Path(__file__).resolve().parents[1] / "configs"
    train = load_config(configs / "c0_synthetic.yaml")
    attack = load_config(configs / "attacks" / "fgsm.yaml")
    c1 = load_config(configs / "c1_synthetic.yaml")

    payloads = trial_pipeline_payloads(
        train,
        spec=TrialSpec("C1.0", 7, 0),
        attack=attack,
        c1=c1,
        splits_dir="data/splits_synthetic/folds/fold_0",
    )

    assert set(payloads) == {"train", "attack", "c1"}
    assert payloads["train"]["exp_id"] == "EXP-SYNTHETIC-001-S07-F00"
    assert payloads["attack"]["exp_id"] == "EXP-SYNTHETIC-FGSM-S07-F00"
    assert payloads["attack"]["attack"]["source_exp_id"] == "EXP-SYNTHETIC-001-S07-F00"
    assert payloads["c1"]["exp_id"] == "EXP-C1-SYNTHETIC-S07-F00"
    assert payloads["c1"]["plasticity"]["source_exp_id"] == "EXP-SYNTHETIC-001-S07-F00"
    for payload in payloads.values():
        assert payload["seed"] == 7
        assert payload["data"]["splits_dir"] == "data/splits_synthetic/folds/fold_0"


def test_trial_pipeline_payloads_rejects_a_broken_chain() -> None:
    configs = Path(__file__).resolve().parents[1] / "configs"
    train = load_config(configs / "c0_synthetic.yaml")
    attack = load_config(configs / "attacks" / "fgsm.yaml")
    c1 = load_config(configs / "c1_synthetic.yaml")
    spec = TrialSpec("C1.0", 7, 0)

    with pytest.raises(ValueError, match="attack"):
        trial_pipeline_payloads(train, spec=spec, c1=c1)

    wrong_source = replace(
        c1, plasticity=replace(c1.plasticity, source_weights_dir=Path("models/other"))
    )
    with pytest.raises(ValueError, match="source_weights_dir"):
        trial_pipeline_payloads(train, spec=spec, c1=wrong_source, attack=attack)

    wrong_attack = replace(attack, training=replace(attack.training, weights_dir=Path("models/c1")))
    with pytest.raises(ValueError, match="weights_dir"):
        trial_pipeline_payloads(train, spec=spec, c1=c1, attack=wrong_attack)


def test_select_trial_metrics_requires_the_sanity_gate_and_the_reference_epsilon() -> None:
    clean = {
        "epsilon": 0.0,
        "attack": None,
        "valid": True,
        "sanity_passed": True,
        "sanity_margin": 0.12,
        "clean_auc": 0.8,
        "delta_auc": 0.0,
        "asr": 0.0,
    }
    fgsm = {
        "epsilon": 0.01,
        "attack": "FGSM",
        "valid": True,
        "sanity_passed": True,
        "clean_auc": 0.8,
        "adv_auc": 0.7,
        "delta_auc": 0.1,
        "asr": 0.25,
    }

    assert select_trial_metrics([clean, fgsm], epsilon=0.01) == {
        "clean_auc": 0.8,
        "adv_auc": 0.7,
        "delta_auc": 0.1,
        "asr": 0.25,
        "sanity_margin": 0.12,
    }

    with pytest.raises(ValueError, match="sanidad"):
        select_trial_metrics([{**clean, "sanity_passed": False}, fgsm], epsilon=0.01)
    with pytest.raises(ValueError, match="epsilon"):
        select_trial_metrics([clean], epsilon=0.01)
    with pytest.raises(ValueError, match="válido"):
        select_trial_metrics([clean, {**fgsm, "valid": False}], epsilon=0.01)


def test_normalize_run_metrics_uses_the_domain_name() -> None:
    assert normalize_run_metrics({"auc": 0.8, "loss": 1.0}) == {"clean_auc": 0.8, "loss": 1.0}
    assert normalize_run_metrics({"loss": 1.0}) == {"loss": 1.0}
    with pytest.raises(ValueError, match="clean_auc"):
        normalize_run_metrics({"auc": 0.8, "clean_auc": 0.7})


def test_parse_condition_plan_accepts_a_path_or_a_chain() -> None:
    assert parse_condition_plan("configs/c0_synthetic.yaml") == ConditionPlan(
        train=Path("configs/c0_synthetic.yaml")
    )
    assert parse_condition_plan(
        {
            "train": "configs/c0_synthetic.yaml",
            "c1": "configs/c1_synthetic.yaml",
            "attack": "configs/attacks/fgsm.yaml",
        }
    ) == ConditionPlan(
        train=Path("configs/c0_synthetic.yaml"),
        c1=Path("configs/c1_synthetic.yaml"),
        attack=Path("configs/attacks/fgsm.yaml"),
    )


def test_parse_condition_plan_is_fail_closed() -> None:
    with pytest.raises(ValueError, match="train"):
        parse_condition_plan({"c1": "configs/c1_synthetic.yaml"})
    with pytest.raises(ValueError, match="juntos"):
        parse_condition_plan({"train": "a.yaml", "c1": "b.yaml"})
    with pytest.raises(ValueError, match="desconocid"):
        parse_condition_plan({"train": "a.yaml", "extra": "b.yaml"})
    with pytest.raises(ValueError, match=r"ruta|mapeo"):
        parse_condition_plan(7)


def _write_run(
    directory: Path,
    *,
    exp_id: str = "EXP-TRIAL-001",
    splits_dir: str = "data/splits_mock/folds/fold_0",
    status: str = "success",
    metrics: dict[str, object] | None = None,
) -> Path:
    run = directory / exp_id
    run.mkdir(parents=True)
    manifest = {
        "schema_version": 1,
        "exp_id": exp_id,
        "status": status,
        "data": {"splits_dir": splits_dir},
    }
    (run / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (run / "metrics.json").write_text(
        json.dumps(metrics if metrics is not None else {"auc": 0.75, "accuracy": 0.8}),
        encoding="utf-8",
    )
    return run


def test_load_trial_metrics_accepts_a_verified_trial(tmp_path: Path) -> None:
    run = _write_run(tmp_path)

    metrics = load_trial_metrics(
        run, exp_id="EXP-TRIAL-001", splits_dir="data/splits_mock/folds/fold_0"
    )

    assert metrics == {"auc": 0.75, "accuracy": 0.8}


def test_load_trial_metrics_skips_the_split_metadata(tmp_path: Path) -> None:
    run = _write_run(tmp_path, metrics={"auc": 0.75, "split": "test"})

    assert load_trial_metrics(run, exp_id="EXP-TRIAL-001") == {"auc": 0.75}


def test_load_trial_metrics_is_fail_closed(tmp_path: Path) -> None:
    run = _write_run(tmp_path)

    with pytest.raises(ValueError, match="exp_id"):
        load_trial_metrics(run, exp_id="EXP-OTHER")
    with pytest.raises(ValueError, match="split"):
        load_trial_metrics(run, exp_id="EXP-TRIAL-001", splits_dir="data/splits_mock/folds/fold_1")

    bad_metrics = _write_run(tmp_path / "bad", metrics={"auc": "alto"})
    with pytest.raises(ValueError, match="no es numérica"):
        load_trial_metrics(bad_metrics, exp_id="EXP-TRIAL-001")

    failed = _write_run(tmp_path / "failed", status="failed")
    with pytest.raises(ValueError, match=r"exitoso|status"):
        load_trial_metrics(failed, exp_id="EXP-TRIAL-001")

    missing = tmp_path / "missing"
    missing.mkdir()
    with pytest.raises(ValueError, match=r"manifiesto|No existe"):
        load_trial_metrics(missing, exp_id="EXP-TRIAL-001")
