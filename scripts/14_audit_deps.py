#!/usr/bin/env python3
"""Fail when ``uv audit`` reports an advisory not covered by the allowlist."""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from darwin_ann.audit import evaluate_audit, parse_audit_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allowlist",
        type=Path,
        default=_PROJECT_ROOT / "security" / "audit-allowlist.json",
        help="JSON con los avisos aceptados y su fecha de revisión",
    )
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=None,
        help="Reporte de uv audit ya capturado; si falta, se ejecuta uv audit",
    )
    parser.add_argument(
        "--today",
        type=str,
        default=date.today().isoformat(),
        help="Fecha de evaluación en formato ISO (para pruebas)",
    )
    return parser


def _run_audit() -> dict:
    completed = subprocess.run(
        ["uv", "audit", "--frozen", "--output-format", "json"],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    # uv audit exits non-zero when it finds vulnerabilities: the JSON is the
    # signal, not the exit code.
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"uv audit no devolvió JSON (exit {completed.returncode}): "
            f"{completed.stderr.strip()[:400]}"
        ) from exc


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = (
        json.loads(args.audit_json.read_text(encoding="utf-8"))
        if args.audit_json is not None
        else _run_audit()
    )
    allowlist = json.loads(args.allowlist.read_text(encoding="utf-8"))
    verdict = evaluate_audit(parse_audit_report(report), allowlist, today=args.today)
    print(json.dumps(verdict.to_dict(), indent=2, ensure_ascii=False, sort_keys=True))
    return 0 if verdict.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
