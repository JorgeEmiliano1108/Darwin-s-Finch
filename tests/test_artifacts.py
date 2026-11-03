"""Contract tests for atomic write-once artifacts (ADR-0009)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from darwin_ann.artifacts import (
    ArtifactCollisionError,
    sha256_bytes,
    sha256_file,
    sha256_json,
    sha256_text,
    write_once,
    write_once_json,
    write_once_parquet,
    write_once_text,
    write_once_yaml,
)


def test_hashes_agree_across_representations() -> None:
    payload = {"b": 2, "a": 1}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    assert sha256_text(canonical) == sha256_bytes(canonical.encode("utf-8"))
    assert sha256_text(canonical) == sha256_json(payload)


def test_sha256_json_is_independent_of_key_order() -> None:
    assert sha256_json({"a": 1, "b": [2, 3]}) == sha256_json({"b": [2, 3], "a": 1})


def test_sha256_file_matches_sha256_bytes(tmp_path: Path) -> None:
    target = tmp_path / "payload.bin"
    target.write_bytes(b"darwin-ann")

    assert sha256_file(target) == sha256_bytes(b"darwin-ann")


def test_write_once_creates_parent_directories(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "deep" / "file.txt"

    result = write_once_text(target, "hello")

    assert result == target
    assert target.read_text(encoding="utf-8") == "hello"


def test_write_once_is_idempotent_for_identical_content(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"
    write_once_text(target, "same")
    first_mtime = target.stat().st_mtime_ns

    write_once_text(target, "same")

    assert target.stat().st_mtime_ns == first_mtime


def test_write_once_rejects_different_content(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"
    write_once_text(target, "first")

    with pytest.raises(ArtifactCollisionError, match="distinto"):
        write_once_text(target, "second")

    assert target.read_text(encoding="utf-8") == "first"


def test_write_once_force_overwrites(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"
    write_once_text(target, "first")

    write_once_text(target, "second", force=True)

    assert target.read_text(encoding="utf-8") == "second"


def test_write_once_cleans_up_when_writer_fails(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"

    def failing_writer(path: Path) -> None:
        path.write_text("partial", encoding="utf-8")
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        write_once(target, failing_writer)

    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob(".*.tmp")) == []


def test_write_once_requires_writer_to_create_file(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="writer"):
        write_once(tmp_path / "file.txt", lambda _path: None)


def test_write_once_json_is_sorted_and_trailing_newline(tmp_path: Path) -> None:
    target = write_once_json(tmp_path / "data.json", {"b": 2, "a": 1})

    text = target.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert text.index('"a"') < text.index('"b"')
    assert json.loads(text) == {"a": 1, "b": 2}


def test_write_once_json_rejects_nan(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"NaN|Out of range"):
        write_once_json(tmp_path / "data.json", {"value": float("nan")})


def test_write_once_yaml_round_trips(tmp_path: Path) -> None:
    import yaml

    target = write_once_yaml(tmp_path / "data.yaml", {"b": [2, 3], "a": 1})

    assert yaml.safe_load(target.read_text(encoding="utf-8")) == {"a": 1, "b": [2, 3]}


def test_write_once_parquet_round_trips(tmp_path: Path) -> None:
    frame = pd.DataFrame({"label": [0, 1], "guide_id": ["g0", "g1"]})
    target = write_once_parquet(tmp_path / "data.parquet", frame)

    result = pd.read_parquet(target)
    pd.testing.assert_frame_equal(result, frame)
