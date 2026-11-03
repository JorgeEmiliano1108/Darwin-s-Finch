"""Tokenizer construction and a deterministic character-level mock.

The production path uses DNABERT-2's tokenizer with a pinned revision. The mock
path never touches the network and replaces special/base tokens consistently so
DataLoaders, tests and attacks can run on a laptop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from darwin_ann.config import ModelConfig

PAD_TOKEN = "[PAD]"
CLS_TOKEN = "[CLS]"
SEP_TOKEN = "[SEP]"
UNK_TOKEN = "[UNK]"
GAP_TOKEN = "-"
_BASE_TOKENS = "ACGT"


def _default_vocab() -> dict[str, int]:
    vocab = {PAD_TOKEN: 0, CLS_TOKEN: 1, SEP_TOKEN: 2, UNK_TOKEN: 3}
    vocab.update({base: index + 4 for index, base in enumerate(_BASE_TOKENS)})
    vocab[GAP_TOKEN] = 8
    return vocab


@dataclass(frozen=True)
class ACGTTokenSpace:
    """Fixed token ids for DNA bases, gaps and special tokens."""

    vocab: dict[str, int] = field(default_factory=_default_vocab)

    def __post_init__(self) -> None:
        required = {PAD_TOKEN, CLS_TOKEN, SEP_TOKEN, UNK_TOKEN, GAP_TOKEN, *_BASE_TOKENS}
        missing = required - set(self.vocab)
        if missing:
            raise ValueError(f"Faltan tokens en el vocabulario: {sorted(missing)}")
        ids = list(self.vocab.values())
        if len(ids) != len(set(ids)):
            raise ValueError("Los token ids deben ser únicos")

    @property
    def vocab_size(self) -> int:
        return max(self.vocab.values()) + 1

    @property
    def pad_token_id(self) -> int:
        return self.vocab[PAD_TOKEN]

    @property
    def cls_token_id(self) -> int:
        return self.vocab[CLS_TOKEN]

    @property
    def sep_token_id(self) -> int:
        return self.vocab[SEP_TOKEN]

    @property
    def unk_token_id(self) -> int:
        return self.vocab[UNK_TOKEN]

    def token_id(self, token: str) -> int:
        return self.vocab.get(token.upper(), self.unk_token_id)

    def encode(self, sequence: str, *, add_special_tokens: bool = True) -> list[int]:
        ids = [self.token_id(token) for token in sequence.upper()]
        if add_special_tokens:
            return [self.cls_token_id, *ids, self.sep_token_id]
        return ids

    def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
        reverse = {value: key for key, value in self.vocab.items()}
        specials = {self.pad_token_id, self.cls_token_id, self.sep_token_id}
        tokens = []
        for token_id in ids:
            if skip_special_tokens and token_id in specials:
                continue
            tokens.append(reverse.get(token_id, UNK_TOKEN))
        return "".join(tokens)


class CharTokenizer:
    """HuggingFace-shaped character tokenizer with no external dependency."""

    def __init__(self, token_space: ACGTTokenSpace | None = None) -> None:
        self.token_space = token_space or ACGTTokenSpace()

    def __call__(
        self,
        sequences: str | list[str],
        *,
        max_length: int = 128,
        padding: str | bool = "max_length",
        truncation: bool = True,
        return_tensors: str | None = "pt",
        add_special_tokens: bool = True,
    ) -> dict[str, Any]:
        if max_length <= 0:
            raise ValueError("max_length debe ser mayor que 0")
        if padding not in {"max_length", True, False, "do_not_pad"}:
            raise ValueError(f"padding no soportado: {padding!r}")
        if return_tensors not in {"pt", None}:
            raise ValueError("return_tensors debe ser 'pt' o None")

        if isinstance(sequences, str):
            sequences = [sequences]
        if not sequences:
            raise ValueError("sequences no puede estar vacío")

        rows: list[list[int]] = []
        for sequence in sequences:
            ids = self.token_space.encode(sequence, add_special_tokens=add_special_tokens)
            if truncation and len(ids) > max_length:
                ids = _truncate(
                    ids,
                    max_length,
                    self.token_space,
                    add_special_tokens=add_special_tokens,
                )
            rows.append(ids)

        width = (
            max(max_length, max(len(row) for row in rows))
            if padding in {"max_length", True}
            else max(len(row) for row in rows)
        )
        pad_id = self.token_space.pad_token_id
        input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
        for row_index, ids in enumerate(rows):
            input_ids[row_index, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row_index, : len(ids)] = 1

        encodings: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if return_tensors is None:
            encodings = {key: value.tolist() for key, value in encodings.items()}
        return encodings

    def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
        return self.token_space.decode(ids, skip_special_tokens=skip_special_tokens)

    def save_pretrained(self, directory: str | Path) -> None:
        """Persist the mock vocabulary in a small, inspectable JSON file."""

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "vocab.json").write_text(_json(self.token_space.vocab), encoding="utf-8")

    def __len__(self) -> int:
        return self.token_space.vocab_size


def _truncate(
    ids: list[int],
    max_length: int,
    space: ACGTTokenSpace,
    *,
    add_special_tokens: bool,
) -> list[int]:
    if not add_special_tokens:
        return ids[:max_length]
    if max_length == 1:
        return [space.cls_token_id]
    if max_length == 2:
        return [space.cls_token_id, space.sep_token_id]
    return [space.cls_token_id, *ids[1:-1][: max_length - 2], space.sep_token_id]


def _json(payload: dict[str, int]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def build_tokenizer(cfg: ModelConfig, *, local_files_only: bool = False) -> Any:
    """Build the mock character tokenizer or the pinned DNABERT-2 tokenizer."""

    if cfg.use_mock:
        return CharTokenizer()

    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        cfg.model_id,
        revision=cfg.revision,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
