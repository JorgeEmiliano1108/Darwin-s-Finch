#!/usr/bin/env python3
"""Run the configured attack matrix on the ``test`` split and cache artifacts."""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from darwin_ann.attack import AttackContext, run_attack, write_attack_run_manifest
from darwin_ann.config import load_config
from darwin_ann.data import build_dataloaders, load_splits
from darwin_ann.model import load_c0
from darwin_ann.reproducibility import set_global_seed
from darwin_ann.runs import sha256_path
from darwin_ann.tokenization import build_tokenizer, token_space_for


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="YAML attack config")
    return parser


def _required_hash(path: Path, label: str) -> str:
    digest = sha256_path(path)
    if digest is None:
        raise FileNotFoundError(f"No existe {label}: {path}")
    return digest


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app = load_config(args.config)
    if app.attack is None:
        raise ValueError(f"La configuración {args.config} no contiene una sección 'attack'")

    set_global_seed(app.seed)

    source_exp_id = app.attack.source_exp_id or app.training.exp_id
    weights_path = Path(app.training.weights_dir) / source_exp_id
    model = load_c0(app.model, weights_path)

    tokenizer = build_tokenizer(app.model)
    token_space = token_space_for(
        tokenizer,
        model_id=app.model.model_id,
        revision=app.model.revision,
    )

    splits = load_splits(app.data)
    loaders = build_dataloaders(splits, tokenizer, app.data)
    test_loader = loaders["test"]

    context = AttackContext(
        model=model,
        token_space=token_space,
        model_hash=_required_hash(weights_path, "los pesos de C0"),
        split_hash=_required_hash(Path(app.data.splits_dir) / "test.parquet", "el split test"),
        max_length=app.data.max_length,
        exp_id=app.exp_id,
        source_exp_id=source_exp_id,
        model_id=app.model.model_id,
        model_revision=app.model.revision,
        split_name="test",
        device=app.training.device,
        results_dir=app.attack.results_dir,
    )

    runs = []
    for epsilon in app.attack.epsilon:
        for iterations in app.attack.iterations:
            result = run_attack(
                test_loader,
                context,
                attack=app.attack.attack,
                epsilon=epsilon,
                iterations=iterations,
                seed=app.seed,
            )
            runs.append(result.summary())

    manifest_path = write_attack_run_manifest(
        app.attack.results_dir,
        exp_id=app.exp_id,
        source_exp_id=source_exp_id,
        model_hash=context.model_hash,
        split_hash=context.split_hash,
        runs=runs,
    )

    print(
        json.dumps(
            {
                "exp_id": app.exp_id,
                "source_exp_id": source_exp_id,
                "results_dir": str(app.attack.results_dir),
                "manifest_path": str(manifest_path),
                "runs": runs,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
