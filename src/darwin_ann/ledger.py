"""Tamper-evident audit ledger with keyed sequence hashes (T-603).

The ledger never stores a raw sequence. Each entry hashes a sequence with an
HMAC key and chains the previous entry hash, so tampering or reordering is
detectable. Deleting the key (crypto-shredding) makes the hashes unlinkable.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from darwin_ann.artifacts import sha256_text, write_once_text

GENESIS_HASH = "0" * 64
ENTRY_SCHEMA_VERSION = 1


class LedgerIntegrityError(RuntimeError):
    """Raised when a ledger entry or its chain does not verify."""


@dataclass(frozen=True)
class LedgerEntry:
    """One immutable audit record."""

    index: int
    sequence_hash: str
    model_version: str
    flags: dict[str, Any]
    previous_hash: str
    entry_hash: str

    def payload(self) -> dict[str, Any]:
        return {
            "schema_version": ENTRY_SCHEMA_VERSION,
            "index": self.index,
            "sequence_hash": self.sequence_hash,
            "model_version": self.model_version,
            "flags": self.flags,
            "previous_hash": self.previous_hash,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.payload(), "entry_hash": self.entry_hash}


def keyed_sequence_hash(sequence: str, *, key: bytes) -> str:
    """Return HMAC-SHA-256 of a sequence; the sequence itself is never stored."""

    if not sequence:
        raise ValueError("sequence no puede estar vacía")
    if not key:
        raise ValueError("key no puede estar vacía")
    return hmac.new(key, sequence.encode("utf-8"), hashlib.sha256).hexdigest()


def append_entry(
    entries: Sequence[LedgerEntry],
    *,
    sequence_hash: str,
    model_version: str,
    flags: Mapping[str, Any] | None = None,
) -> LedgerEntry:
    """Append one entry that chains the last hash (or the genesis hash)."""

    _validate_hash(sequence_hash, "sequence_hash")
    if not model_version.strip():
        raise ValueError("model_version no puede estar vacío")
    entry_flags = dict(flags or {})
    try:
        json.dumps(entry_flags, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise TypeError("flags debe ser serializable a JSON sin NaN") from error
    for index, entry in enumerate(entries):
        if entry.index != index:
            raise LedgerIntegrityError(f"Entrada {index} con índice inesperado {entry.index}")

    index = len(entries)
    previous_hash = entries[-1].entry_hash if entries else GENESIS_HASH
    payload = {
        "schema_version": ENTRY_SCHEMA_VERSION,
        "index": index,
        "sequence_hash": sequence_hash,
        "model_version": model_version,
        "flags": entry_flags,
        "previous_hash": previous_hash,
    }
    return LedgerEntry(
        index=index,
        sequence_hash=sequence_hash,
        model_version=model_version,
        flags=entry_flags,
        previous_hash=previous_hash,
        entry_hash=sha256_text(json.dumps(payload, sort_keys=True, ensure_ascii=False)),
    )


def verify_chain(entries: Sequence[LedgerEntry]) -> None:
    """Verify indices, previous hashes and entry hashes; raise on any mismatch."""

    previous = GENESIS_HASH
    for index, entry in enumerate(entries):
        if entry.index != index:
            raise LedgerIntegrityError(
                f"Entrada {index}: índice {entry.index} no coincide con su posición"
            )
        if entry.previous_hash != previous:
            raise LedgerIntegrityError(f"Entrada {index}: previous_hash no coincide")
        expected = sha256_text(json.dumps(entry.payload(), sort_keys=True, ensure_ascii=False))
        if entry.entry_hash != expected:
            raise LedgerIntegrityError(f"Entrada {index}: entry_hash no coincide")
        previous = entry.entry_hash


def write_ledger(path: str | Path, entries: Sequence[LedgerEntry], *, force: bool = False) -> Path:
    """Write the ledger as JSON Lines, once and atomically."""

    verify_chain(entries)
    lines = [json.dumps(entry.to_dict(), sort_keys=True, ensure_ascii=False) for entry in entries]
    text = "\n".join(lines) + ("\n" if lines else "")
    return write_once_text(path, text, force=force)


def read_ledger(path: str | Path) -> tuple[LedgerEntry, ...]:
    """Read and verify a JSON Lines ledger."""

    entries: list[LedgerEntry] = []
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        payload = json.loads(line)
        try:
            entries.append(
                LedgerEntry(
                    index=int(payload["index"]),
                    sequence_hash=str(payload["sequence_hash"]),
                    model_version=str(payload["model_version"]),
                    flags=dict(payload["flags"]),
                    previous_hash=str(payload["previous_hash"]),
                    entry_hash=str(payload["entry_hash"]),
                )
            )
        except (KeyError, TypeError, ValueError) as error:
            raise LedgerIntegrityError(f"Línea {line_number} inválida") from error
    verify_chain(entries)
    return tuple(entries)


def _validate_hash(value: str, name: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{name} debe ser un SHA-256 hexadecimal de 64 caracteres")
