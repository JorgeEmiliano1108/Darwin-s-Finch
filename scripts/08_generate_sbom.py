#!/usr/bin/env python3
"""Generate a CycloneDX SBOM with a license inventory for the locked environment."""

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

from darwin_ann.sbom import build_cyclonedx, collect_packages, license_inventory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/sbom.cdx.json"),
        help="Ruta de salida (default: docs/sbom.cdx.json)",
    )
    parser.add_argument("--project", default="Darwin-Finch", help="Nombre del proyecto")
    parser.add_argument("--version", default="0.1.0", help="Versión del proyecto")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    packages = collect_packages()
    document = build_cyclonedx(
        packages,
        project=args.project,
        version=args.version,
        properties={"darwin:vendor:genoarmory": "commit efa462d (MIT)"},
    )
    inventory = license_inventory(packages)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"SBOM: {args.output} ({len(document['components'])} componentes)")
    for license_name, entries in inventory.items():
        print(f"  {license_name}: {len(entries)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
