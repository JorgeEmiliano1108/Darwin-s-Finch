"""Tokenizer construction and a deterministic character-level mock.

The production path uses DNABERT-2's tokenizer with a pinned revision. The mock
path never touches the network and replaces special/base tokens consistently so
DataLoaders, tests and attacks can run on a laptop.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch

from darwin_ann.config import ModelConfig

PAD_TOKEN = "[PAD]"
CLS_TOKEN = "[CLS]"
SEP_TOKEN = "[SEP]"
UNK_TOKEN = "[UNK]"
GAP_TOKEN = "-"
_BASE_TOKENS = "ACGT"


class TokenSpace(Protocol):
    """The token-level seam used by attacks.

    Callers need to know which ids may replace which other ids, which ids are
    special, and a stable identity for the adversarial cache. They do not need
    to know whether the tokenizer is the deterministic character adapter or a
    HuggingFace BPE tokenizer.
    """

    @property
    def identity(self) -> str:
        """Stable, content-sensitive identity used in cache keys."""

    @property
    def candidate_ids(self) -> tuple[int, ...]:
        """Token ids that may be substituted *to* and *from*."""

    @property
    def pad_token_id(self) -> int:
        """Padding id, never eligible for substitution."""

    def is_special(self, token_id: int) -> bool:
        """Whether ``token_id`` is a special token."""

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        """Decode ids back to a sequence."""


def _vocab_identity(prefix: str, vocab: dict[str, int]) -> str:
    payload = json.dumps(vocab, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(payload).hexdigest()}"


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
    def identity(self) -> str:
        return _vocab_identity("acgt", self.vocab)

    @property
    def candidate_ids(self) -> tuple[int, ...]:
        return tuple(self.vocab[token] for token in _BASE_TOKENS)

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

    def is_special(self, token_id: int) -> bool:
        return token_id in {
            self.pad_token_id,
            self.cls_token_id,
            self.sep_token_id,
            self.unk_token_id,
        }

    def encode(self, sequence: str, *, add_special_tokens: bool = True) -> list[int]:
        ids = [self.token_id(token) for token in sequence.upper()]
        if add_special_tokens:
            return [self.cls_token_id, *ids, self.sep_token_id]
        return ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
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


@dataclass(frozen=True)
class HFTokenSpace:
    """Token-space adapter for a HuggingFace tokenizer.

    Only single-base tokens are eligible. Substituting a multi-base BPE token
    would change the aligned sequence length and break the L0 budget, so those
    positions are left untouched.
    """

    tokenizer: Any = field(compare=False, repr=False)
    identity: str
    base_tokens: tuple[str, ...] = _BASE_TOKENS

    def __post_init__(self) -> None:
        if not self.identity:
            raise ValueError("identity no puede estar vacío")
        if not self.base_tokens:
            raise ValueError("base_tokens no puede estar vacío")
        ids = self.candidate_ids
        if len(ids) != len(set(ids)):
            raise ValueError("Los token ids candidatos deben ser únicos")
        if any(self.is_special(token_id) for token_id in ids):
            raise ValueError("Los tokens candidatos no pueden ser especiales")

    @property
    def candidate_ids(self) -> tuple[int, ...]:
        ids = tuple(int(self.tokenizer.convert_tokens_to_ids(token)) for token in self.base_tokens)
        unknown = getattr(self.tokenizer, "unk_token_id", None)
        if unknown is not None and any(token_id == int(unknown) for token_id in ids):
            raise ValueError(
                "El tokenizer no contiene todos los tokens base "
                f"{self.base_tokens!r}; no se puede construir el espacio de ataque"
            )
        return ids

    @property
    def pad_token_id(self) -> int:
        pad = getattr(self.tokenizer, "pad_token_id", None)
        if pad is None:
            raise ValueError("El tokenizer no define pad_token_id")
        return int(pad)

    def is_special(self, token_id: int) -> bool:
        special = getattr(self.tokenizer, "all_special_ids", ()) or ()
        return int(token_id) in {int(value) for value in special}

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        return str(self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens))


def token_space_for(
    tokenizer: Any,
    *,
    model_id: str | None = None,
    revision: str | None = None,
) -> TokenSpace:
    """Return the attack token-space adapter for ``tokenizer``."""

    if isinstance(tokenizer, CharTokenizer):
        return tokenizer.token_space

    vocab = getattr(tokenizer, "get_vocab", None)
    vocab_hash = ""
    if callable(vocab):
        vocab_hash = hashlib.sha256(
            json.dumps(dict(vocab()), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    identity = f"hf:{model_id or 'unknown'}@{revision or 'main'}:{vocab_hash}"
    return HFTokenSpace(tokenizer=tokenizer, identity=identity)
