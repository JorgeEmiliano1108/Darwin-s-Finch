"""Atomic, write-once artifact storage with content hashes (ADR-0009).

The public interface is small on purpose:

- ``sha256_*`` compute hashes for files, bytes, text and JSON payloads.
- ``write_once`` writes a file atomically and refuses to overwrite different
  content unless ``force=True``.
- ``write_once_text/json/yaml/parquet`` are the common adapters.

Everything else (run layout, manifests) lives in ``runs.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


class ArtifactCollisionError(FileExistsError):
    """Raised when a write-once artifact already exists with different content."""


def sha256_bytes(data: bytes) -> str:
    """Return the SHA-256 hex digest of ``data``."""

    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str, *, encoding: str = "utf-8") -> str:
    """Return the SHA-256 hex digest of ``text``."""

    return sha256_bytes(text.encode(encoding))


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 hex digest of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(payload: Any) -> str:
    """Return the SHA-256 of a canonical JSON representation."""

    text = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    )
    return sha256_text(text)


def write_once(
    path: str | Path,
    writer: Callable[[Path], None],
    *,
    force: bool = False,
) -> Path:
    """Write ``path`` atomically, once.

    ``writer`` receives a temporary path in the same directory. If the target
    already exists:

    - with identical content, the write is a no-op (idempotent);
    - with different content, ``ArtifactCollisionError`` is raised unless
      ``force=True``.
    """

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Path | None = None
    try:
        descriptor, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=target.parent,
        )
        os.close(descriptor)
        tmp_path = Path(tmp_name)
        # ``mkstemp`` creates the file; remove it so the writer owns creation.
        tmp_path.unlink()

        writer(tmp_path)
        if not tmp_path.exists():
            raise RuntimeError(f"El writer no creó el artefacto temporal para {target}")

        if target.exists() and not force:
            if sha256_file(target) == sha256_file(tmp_path):
                tmp_path.unlink()
                return target
            raise ArtifactCollisionError(
                f"El artefacto {target} ya existe con contenido distinto. "
                "Usa force=True si quieres regenerarlo."
            )

        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
        return target
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def write_once_text(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    force: bool = False,
) -> Path:
    """Write text once, atomically."""

    def _writer(tmp: Path) -> None:
        tmp.write_text(text, encoding=encoding)

    return write_once(path, _writer, force=force)


def write_once_json(
    path: str | Path,
    payload: Any,
    *,
    force: bool = False,
) -> Path:
    """Write a JSON payload once, atomically and without NaN."""

    text = json.dumps(
        payload,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    )
    return write_once_text(path, text + "\n", force=force)


def write_once_yaml(
    path: str | Path,
    payload: Any,
    *,
    force: bool = False,
) -> Path:
    """Write a YAML payload once, atomically."""

    text = yaml.safe_dump(payload, sort_keys=True, allow_unicode=True)
    return write_once_text(path, text, force=force)


def write_once_parquet(
    path: str | Path,
    frame: pd.DataFrame,
    *,
    force: bool = False,
) -> Path:
    """Write a DataFrame as Parquet once, atomically."""

    def _writer(tmp: Path) -> None:
        frame.to_parquet(tmp, index=False)

    return write_once(path, _writer, force=force)
