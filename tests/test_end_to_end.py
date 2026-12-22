"""End-to-end test for the synthetic C0 pipeline on the real checkpoint."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

from darwin_ann.attack import l0_budget
from darwin_ann.config import ModelConfig
from darwin_ann.data import detect_split_leaks
from darwin_ann.tokenization import build_tokenizer, token_space_for

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT_ROOT / "configs" / "c0_synthetic.yaml"
C1_CONFIG = PROJECT_ROOT / "configs" / "c1_synthetic.yaml"
ATTACK_CONFIG = PROJECT_ROOT / "configs" / "attacks" / "fgsm.yaml"
NEGATIVES_CONFIG = PROJECT_ROOT / "configs" / "negatives_synthetic.yaml"


def _run(
    script: str,
    cwd: Path,
    config: Path = CONFIG,
) -> subprocess.CompletedProcess[str]:
    return _run_tool(script, cwd, ["--config", str(config)])


def _run_tool(
    script: str,
    cwd: Path,
    args: list[str],
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / script), *args],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_prepare_data_derives_negatives_from_the_configured_policy(tmp_path: Path) -> None:
    prepare = _run("01_prepare_data.py", tmp_path, config=NEGATIVES_CONFIG)
    assert prepare.returncode == 0, prepare.stderr

    splits_dir = tmp_path / "data" / "splits_negatives_synthetic"
    manifest = json.loads((splits_dir / "manifest.json").read_text(encoding="utf-8"))
    policy = json.loads((splits_dir / "negatives_policy.json").read_text(encoding="utf-8"))

    assert policy["strategy"] == "cross_guide"
    assert policy["seed"] == 42
    assert policy["n_negatives"] > 0
    assert manifest["schema_version"] == 2
    assert manifest["protocol"] == "holdout"
    assert manifest["grouping"]["unit"] == "guide_seq"
    assert manifest["grouping"]["n_groups"] == manifest["dataset"]["n_unique_guide_seqs"]
    assert manifest["negatives"]["enabled"]
    assert manifest["negatives"]["realized_ratio"] > 0
    assert manifest["dataset"]["n_records"] > 0
    assert 0.0 < manifest["splits"]["train"]["positive_rate"] < 1.0

    splits = {
        name: pd.read_parquet(splits_dir / f"{name}.parquet") for name in ("train", "val", "test")
    }
    ids = pd.concat([split["record_id"] for split in splits.values()], ignore_index=True)
    assert ids.is_unique
    assert not detect_split_leaks(splits, target_identity=0.9)


def test_prepare_data_check_reports_without_writing(tmp_path: Path) -> None:
    checked = _run_tool(
        "01_prepare_data.py",
        tmp_path,
        ["--config", str(NEGATIVES_CONFIG), "--check"],
    )
    assert checked.returncode == 0, checked.stderr
    report = json.loads(checked.stdout)
    assert report["holdout"]["feasible"]
    assert not (tmp_path / "data" / "splits_negatives_synthetic").exists()


def test_run_matrix_plans_without_executing_and_rejects_a_bad_matrix(tmp_path: Path) -> None:
    matrix = {
        "output_dir": "results/matrix/EXP-PLAN",
        "conditions": {"C0": "configs/c0_synthetic.yaml"},
        "seeds": [1, 2],
        "folds": [0],
    }
    path = tmp_path / "matrix.yaml"
    path.write_text(yaml.safe_dump(matrix), encoding="utf-8")

    planned = _run_tool("09_run_matrix.py", tmp_path, ["--matrix", str(path)])
    assert planned.returncode == 0, planned.stderr
    plan = json.loads(
        (tmp_path / "results" / "matrix" / "EXP-PLAN" / "plan.json").read_text(encoding="utf-8")
    )
    assert plan["n_trials"] == 2
    assert plan["trials"] == ["C0-S01-F00", "C0-S02-F00"]

    del matrix["seeds"]
    path.write_text(yaml.safe_dump(matrix), encoding="utf-8")
    invalid = _run_tool("09_run_matrix.py", tmp_path, ["--matrix", str(path)])
    assert invalid.returncode != 0
    assert "seeds" in invalid.stderr


def test_run_matrix_plans_a_c1_chain(tmp_path: Path) -> None:
    matrix = {
        "output_dir": "results/matrix/EXP-PLAN-CHAIN",
        "conditions": {
            "C0": str(CONFIG),
            "C1.0": {
                "train": str(CONFIG),
                "c1": str(C1_CONFIG),
                "attack": str(ATTACK_CONFIG),
            },
        },
        "seeds": [1],
        "folds": [0],
    }
    path = tmp_path / "matrix.yaml"
    path.write_text(yaml.safe_dump(matrix), encoding="utf-8")

    planned = _run_tool("09_run_matrix.py", tmp_path, ["--matrix", str(path)])
    assert planned.returncode == 0, planned.stderr
    plan = json.loads(
        (tmp_path / "results" / "matrix" / "EXP-PLAN-CHAIN" / "plan.json").read_text(
            encoding="utf-8"
        )
    )
    assert plan["conditions"] == ["C0", "C1.0"]
    assert plan["n_trials"] == 2

    matrix["conditions"]["C1.0"] = {"train": str(CONFIG), "c1": str(C1_CONFIG)}
    path.write_text(yaml.safe_dump(matrix), encoding="utf-8")
    invalid = _run_tool("09_run_matrix.py", tmp_path, ["--matrix", str(path)])
    assert invalid.returncode != 0
    assert "juntos" in invalid.stderr


def test_run_matrix_rejects_a_c1_trial_that_fails_the_sanity_gate(tmp_path: Path) -> None:
    prepare = _run("01_prepare_data.py", tmp_path)
    assert prepare.returncode == 0, prepare.stderr

    splits = tmp_path / "data" / "splits_synthetic"
    fold_dir = splits / "folds" / "fold_0"
    fold_dir.mkdir(parents=True)
    for name in ("train.parquet", "val.parquet", "test.parquet", "manifest.json"):
        (fold_dir / name).symlink_to(splits / name)

    matrix = {
        "output_dir": "results/matrix/EXP-CHAIN",
        "budget_gpu_hours": 10,
        "reference_epsilon": 0.01,
        "folds_dir": "data/splits_synthetic/folds",
        "conditions": {
            "C1.0": {
                "train": str(CONFIG),
                "c1": str(C1_CONFIG),
                "attack": str(ATTACK_CONFIG),
            }
        },
        "seeds": [1],
        "folds": [0],
    }
    path = tmp_path / "matrix.yaml"
    path.write_text(yaml.safe_dump(matrix), encoding="utf-8")

    executed = _run_tool(
        "09_run_matrix.py",
        tmp_path,
        ["--matrix", str(path), "--execute", "--timeout-seconds", "1800"],
    )
    assert executed.returncode != 0
    assert "sanidad" in executed.stderr

    matrix_dir = tmp_path / "results" / "matrix" / "EXP-CHAIN"
    assert not (matrix_dir / "trials" / "C1.0-S01-F00.json").exists()
    assert not (matrix_dir / "aggregates.json").exists()

    # The four steps ran: the gate, not a wiring error, is what stops the trial.
    for artifact in (
        "results/runs/EXP-SYNTHETIC-001-S01-F00/run_manifest.json",
        "results/runs/EXP-C1-SYNTHETIC-S01-F00/run_manifest.json",
        "results/adversarial/attack_runs/EXP-SYNTHETIC-FGSM-S01-F00.json",
    ):
        assert (tmp_path / artifact).exists(), artifact


def test_run_matrix_execute_failure_writes_no_aggregates(tmp_path: Path) -> None:
    matrix = {
        "output_dir": "results/matrix/EXP-FAIL",
        "conditions": {"C0": str(CONFIG)},
        "seeds": [1],
        "folds": [0],
        "folds_dir": "data/does-not-exist/folds",
    }
    path = tmp_path / "matrix.yaml"
    path.write_text(yaml.safe_dump(matrix), encoding="utf-8")

    failed = _run_tool(
        "09_run_matrix.py",
        tmp_path,
        ["--matrix", str(path), "--execute", "--timeout-seconds", "120"],
    )

    assert failed.returncode != 0
    assert not (tmp_path / "results" / "matrix" / "EXP-FAIL" / "aggregates.json").exists()


def test_synthetic_pipeline_produces_real_artifacts(tmp_path: Path) -> None:
    prepare = _run("01_prepare_data.py", tmp_path)
    assert prepare.returncode == 0, prepare.stderr
    assert "Datos sintéticos" in prepare.stderr

    raw = tmp_path / "data" / "raw" / "circle_seq_synthetic" / "synthetic_circle_seq.parquet"
    processed = tmp_path / "data" / "processed" / "circle_seq_synthetic.parquet"
    splits_dir = tmp_path / "data" / "splits_synthetic"
    assert raw.exists()
    assert processed.exists()
    for name in ("train", "val", "test"):
        assert (splits_dir / f"{name}.parquet").exists()

    split_manifest = json.loads((splits_dir / "manifest.json").read_text(encoding="utf-8"))
    assert split_manifest["dataset"]["n_records"] == len(pd.read_parquet(processed))

    train = _run("02_finetune_c0.py", tmp_path)
    assert train.returncode == 0, train.stderr

    run_directory = tmp_path / "results" / "runs" / "EXP-SYNTHETIC-001"
    weights_directory = tmp_path / "models" / "c0" / "EXP-SYNTHETIC-001"
    assert (run_directory / "run_manifest.json").exists()
    assert (run_directory / "metrics.json").exists()
    assert (run_directory / "resolved_config.yaml").exists()
    assert (run_directory / "training_history.json").exists()
    assert (weights_directory / "pytorch_model.bin").exists()

    run_manifest = json.loads((run_directory / "run_manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_directory / "metrics.json").read_text(encoding="utf-8"))

    assert run_manifest["exp_id"] == "EXP-SYNTHETIC-001"
    assert run_manifest["status"] == "success"
    assert run_manifest["metrics"] == metrics
    assert run_manifest["data"]["processed_sha256"] == _sha256(processed)
    for name in ("train", "val", "test"):
        assert run_manifest["data"]["split_sha256"][name] == _sha256(splits_dir / f"{name}.parquet")
    n_test = len(pd.read_parquet(splits_dir / "test.parquet"))
    assert metrics["split"] == "test"
    assert metrics["n_examples"] == n_test
    assert 0.0 <= metrics["auc"] <= 1.0
    sha = run_manifest["environment"]["git_sha"]
    assert sha == "unknown" or len(sha) == 40

    c1 = _run("03_build_c1.py", tmp_path, C1_CONFIG)
    assert c1.returncode == 0, c1.stderr
    c1_payload = json.loads(c1.stdout)
    c1_run = tmp_path / "results" / "runs" / "EXP-C1-SYNTHETIC"
    c1_weights = tmp_path / "models" / "c1" / "EXP-C1-SYNTHETIC"
    assert c1_payload["weights_dir"] == str(Path("models") / "c1" / "EXP-C1-SYNTHETIC")
    for name in ("run_manifest.json", "metrics.json", "resolved_config.yaml"):
        assert (c1_run / name).exists()
    for name in ("pytorch_model.bin", "config.json", "pruning_masks.pt", "diversity_masks.pt"):
        assert (c1_weights / name).exists()

    c1_manifest = json.loads((c1_run / "run_manifest.json").read_text(encoding="utf-8"))
    c1_plasticity = json.loads((c1_weights / "plasticity.json").read_text(encoding="utf-8"))
    assert c1_manifest["exp_id"] == "EXP-C1-SYNTHETIC"
    assert c1_manifest["training"]["source_exp_id"] == "EXP-SYNTHETIC-001"
    assert c1_manifest["training"]["recovery_epochs"] == 1
    assert (c1_run / "training_history.json").exists()
    assert c1_plasticity["source_exp_id"] == "EXP-SYNTHETIC-001"
    assert c1_plasticity["source_weights_sha256"] == run_manifest["weights"]["sha256"]
    assert c1_plasticity["pruning_masks_sha256"] == _sha256(c1_weights / "pruning_masks.pt")
    assert 0.0 <= c1_payload["metrics"]["auc"] <= 1.0

    attack = _run("04_run_attacks.py", tmp_path, ATTACK_CONFIG)
    assert attack.returncode == 0, attack.stderr
    attack_payload = json.loads(attack.stdout)
    assert attack_payload["exp_id"] == "EXP-SYNTHETIC-FGSM"
    assert attack_payload["source_exp_id"] == "EXP-SYNTHETIC-001"
    assert len(attack_payload["runs"]) == 3
    assert all(run["from_cache"] is False for run in attack_payload["runs"])
    assert all(len(run["cache_key"]) == 64 for run in attack_payload["runs"])
    assert all(run["n_examples"] == n_test for run in attack_payload["runs"])

    adversarial_dir = tmp_path / "results" / "adversarial"
    cache_keys = [run["cache_key"] for run in attack_payload["runs"]]
    assert len(set(cache_keys)) == 3
    model_cfg = ModelConfig()
    token_space = token_space_for(
        build_tokenizer(model_cfg, local_files_only=True),
        model_id=model_cfg.model_id,
        revision=model_cfg.revision,
    )
    candidates = torch.tensor(token_space.candidate_ids)
    for run in attack_payload["runs"]:
        cache_key = run["cache_key"]
        artifact = adversarial_dir / f"{cache_key}.pt"
        manifest = adversarial_dir / f"{cache_key}.json"
        assert artifact.exists()
        assert manifest.exists()
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        assert metadata["artifact_sha256"] == _sha256(artifact)
        assert metadata["split_hash"] == _sha256(splits_dir / "test.parquet")
        payload = torch.load(artifact, map_location="cpu", weights_only=True)
        assert payload["adv_input_ids"].shape[0] == n_test
        changed = payload["adv_input_ids"] != payload["clean_input_ids"]
        eligible = payload["attention_mask"].bool() & torch.isin(
            payload["clean_input_ids"], candidates
        )
        # Only eligible single-base positions may change, within the L0 budget.
        assert not bool((changed & ~eligible).any())
        for row in range(n_test):
            assert int(changed[row].sum()) <= l0_budget(run["epsilon"], int(eligible[row].sum()))

    cached = _run("04_run_attacks.py", tmp_path, ATTACK_CONFIG)
    assert cached.returncode == 0, cached.stderr
    cached_payload = json.loads(cached.stdout)
    assert [run["cache_key"] for run in cached_payload["runs"]] == cache_keys
    assert all(run["from_cache"] is True for run in cached_payload["runs"])

    attack_manifest = adversarial_dir / "attack_runs" / "EXP-SYNTHETIC-FGSM.json"
    assert attack_manifest.exists()
    manifest_payload = json.loads(attack_manifest.read_text(encoding="utf-8"))
    assert manifest_payload["exp_id"] == "EXP-SYNTHETIC-FGSM"
    assert manifest_payload["source_exp_id"] == "EXP-SYNTHETIC-001"
    assert manifest_payload["model_hash"] == run_manifest["weights"]["sha256"]
    assert {run["cache_key"] for run in manifest_payload["runs"]} == set(cache_keys)

    metrics = _run_tool(
        "05_compute_metrics.py",
        tmp_path,
        [
            "--run",
            "results/runs/EXP-SYNTHETIC-001/run_manifest.json",
            "--attacks",
            "results/adversarial/attack_runs/EXP-SYNTHETIC-FGSM.json",
        ],
    )
    assert metrics.returncode == 0, metrics.stderr
    metrics_payload = json.loads(metrics.stdout)
    assert len(metrics_payload["records"]) == 4
    assert all(record["valid"] is True for record in metrics_payload["records"])
    assert all(record["status"] == "Completado" for record in metrics_payload["records"])
    assert all(record["model"] == "C0" for record in metrics_payload["records"])
    for path in metrics_payload["files"]:
        assert (tmp_path / path).exists()

    c1_metrics = _run_tool(
        "05_compute_metrics.py",
        tmp_path,
        [
            "--run",
            "results/runs/EXP-C1-SYNTHETIC/run_manifest.json",
            "--attacks",
            "results/adversarial/attack_runs/EXP-SYNTHETIC-FGSM.json",
        ],
    )
    assert c1_metrics.returncode == 0, c1_metrics.stderr
    c1_records = json.loads(c1_metrics.stdout)["records"]
    assert all(record["model"] == "C1" for record in c1_records)
    assert all(
        record["generator_model_hash"] == run_manifest["weights"]["sha256"] for record in c1_records
    )

    adapted = _run_tool(
        "05_compute_metrics.py",
        tmp_path,
        [
            "--adapt",
            "--run",
            "results/runs/EXP-C1-SYNTHETIC/run_manifest.json",
            "--attacks",
            "results/adversarial/attack_runs/EXP-SYNTHETIC-FGSM.json",
        ],
    )
    assert adapted.returncode == 0, adapted.stderr
    adapted_records = json.loads(adapted.stdout)["records"]
    assert adapted_records[0]["exp_id"].endswith("-ADAPTED")
    assert adapted_records[1]["ood_fraction_adv"] is not None
    assert adapted_records[1]["mean_temperature_adv"] > 0.0

    tracking_doc = tmp_path / "TRACKING.md"
    tracking_doc.write_text(
        "# Tracking\n\n<!-- TRACKING:START -->\nold\n<!-- TRACKING:END -->\n",
        encoding="utf-8",
    )
    tracking = _run_tool(
        "06_update_tracking.py",
        tmp_path,
        ["--metrics-dir", "results/metrics", "--doc", str(tracking_doc)],
    )
    assert tracking.returncode == 0, tracking.stderr
    rendered = tracking_doc.read_text(encoding="utf-8")
    assert "| EXP-SYNTHETIC-001 | C0 | None |" in rendered
    assert "| EXP-C1-SYNTHETIC | C1 | None |" in rendered
    assert "| Completado |" in rendered

    checked = _run_tool(
        "06_update_tracking.py",
        tmp_path,
        ["--metrics-dir", "results/metrics", "--doc", str(tracking_doc), "--check"],
    )
    assert checked.returncode == 0, checked.stderr
