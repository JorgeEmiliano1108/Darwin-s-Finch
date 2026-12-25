from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

from darwin_ann.data import REQUIRED_COLUMNS

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "15_ingest_circle_seq.py"


def _load_ingest_module():
    spec = importlib.util.spec_from_file_location("ingest_circle_seq", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_ingest_script_writes_canonical_parquet_and_manifest(tmp_path: Path) -> None:
    raw = pd.DataFrame(
        [
            {
                "Chromosome": "chr1",
                "Start": 100,
                "End": 122,
                "Nuclease_Read_Count": 5,
                "Strand": "+",
                "Site_Sequence": "ACGTACGTACGTACGTACGAAT",
                "Site_Substitution_Number": 1,
                "Site_Sequence_Gaps_Allowed": "",
                "Target_Sequence": "ACGTACGTACGTACGTACGTNG",
                "Realigned_Target_Sequence": "none",
                "Target_site": "G1",
                "Cell": "C1",
            }
        ]
    )
    inp = tmp_path / "in.txt"
    raw.to_csv(inp, sep="\t", index=False)
    out = tmp_path / "out.parquet"
    manifest = tmp_path / "manifest.json"

    mod = _load_ingest_module()
    rc = mod.main(
        [
            "--input",
            str(inp),
            "--output",
            str(out),
            "--manifest",
            str(manifest),
            "--source-name",
            "test",
        ]
    )
    assert rc == 0

    got = pd.read_parquet(out)
    assert list(got.columns) == list(REQUIRED_COLUMNS)
    assert got["source_assay"].tolist() == ["CIRCLE-Seq"]
    payload = json.loads(manifest.read_text())
    assert payload["split_ready"] is False
    assert payload["n_records"] == 1
    assert payload["input"]["sha256"]
    assert payload["output"]["sha256"]
