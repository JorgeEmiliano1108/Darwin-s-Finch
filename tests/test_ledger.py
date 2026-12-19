"""Contract tests for the audit ledger (T-603)."""

from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path

import pytest

from darwin_ann.ledger import (
    GENESIS_HASH,
    LedgerEntry,
    LedgerIntegrityError,
    append_entry,
    keyed_sequence_hash,
    read_ledger,
    verify_chain,
    write_ledger,
)

KEY = b"k" * 32
SEQUENCE = "ACGTACGTACGTACGTACGT"


def _chain(size: int = 3) -> tuple[LedgerEntry, ...]:
    entries: list[LedgerEntry] = []
    for index in range(size):
        entries.append(
            append_entry(
                entries,
                sequence_hash=keyed_sequence_hash(SEQUENCE, key=KEY),
                model_version=f"Darwin-Finch-0.{index}",
                flags={"split": "test", "index": index},
            )
        )
    return tuple(entries)


def test_keyed_hash_is_stable_and_key_dependent() -> None:
    first = keyed_sequence_hash(SEQUENCE, key=KEY)
    second = keyed_sequence_hash(SEQUENCE, key=KEY)
    other = keyed_sequence_hash(SEQUENCE, key=b"z" * 32)

    assert first == second
    assert first != other
    assert len(first) == 64


def test_keyed_hash_does_not_contain_the_sequence() -> None:
    digest = keyed_sequence_hash(SEQUENCE, key=KEY)

    assert SEQUENCE not in digest
    assert "ACGT" not in digest


def test_keyed_hash_rejects_empty_inputs() -> None:
    with pytest.raises(ValueError, match="sequence"):
        keyed_sequence_hash("", key=KEY)
    with pytest.raises(ValueError, match="key"):
        keyed_sequence_hash(SEQUENCE, key=b"")


def test_append_builds_a_chain_from_genesis() -> None:
    entries = _chain()

    assert entries[0].previous_hash == GENESIS_HASH
    assert [entry.index for entry in entries] == [0, 1, 2]
    for previous, current in itertools.pairwise(entries):
        assert current.previous_hash == previous.entry_hash


def test_chain_verifies() -> None:
    verify_chain(_chain())


def test_empty_chain_verifies() -> None:
    verify_chain(())


def test_tampered_entry_breaks_verification() -> None:
    entries = list(_chain())
    entries[1] = dataclasses.replace(entries[1], model_version="modelo-falso")

    with pytest.raises(LedgerIntegrityError, match="entry_hash"):
        verify_chain(entries)


def test_removed_entry_breaks_verification() -> None:
    entries = list(_chain())
    del entries[1]

    with pytest.raises(LedgerIntegrityError):
        verify_chain(entries)


def test_reordered_entries_break_verification() -> None:
    entries = list(_chain())
    entries[0], entries[1] = entries[1], entries[0]

    with pytest.raises(LedgerIntegrityError):
        verify_chain(entries)


def test_append_rejects_an_inconsistent_chain() -> None:
    entries = list(_chain())
    entries[0] = dataclasses.replace(entries[0], index=5)

    with pytest.raises(LedgerIntegrityError, match="índice"):
        append_entry(entries, sequence_hash="a" * 64, model_version="v")


def test_ledger_roundtrip_is_write_once(tmp_path: Path) -> None:
    entries = _chain()
    path = tmp_path / "ledger" / "audit.jsonl"

    write_ledger(path, entries)

    assert read_ledger(path) == entries
    write_ledger(path, entries)  # idempotente: mismo contenido
    extended = (*entries, append_entry(entries, sequence_hash="a" * 64, model_version="v"))
    with pytest.raises(FileExistsError):
        write_ledger(path, extended)


def test_ledger_rejects_invalid_flags() -> None:
    with pytest.raises(TypeError, match="flags"):
        append_entry((), sequence_hash="a" * 64, model_version="v", flags={"bad": object()})


def test_ledger_rejects_an_invalid_sequence_hash() -> None:
    with pytest.raises(ValueError, match="sequence_hash"):
        append_entry((), sequence_hash="not-a-hash", model_version="v")


def test_read_ledger_rejects_a_tampered_file(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    write_ledger(path, _chain())
    text = path.read_text(encoding="utf-8").replace("Darwin-Finch-0.1", "Darwin-Finch-9.9")
    path.write_text(text, encoding="utf-8")

    with pytest.raises(LedgerIntegrityError):
        read_ledger(path)
