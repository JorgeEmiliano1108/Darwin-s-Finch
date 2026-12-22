"""DNABERT-2 tokenizer construction and the attack token-space adapter.

The production path uses DNABERT-2's tokenizer with a pinned revision. Attacks
interact with it through the small ``TokenSpace`` protocol so they never depend
on HuggingFace specifics.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from darwin_ann.config import ModelConfig

_BASE_TOKENS = "ACGT"


class TokenSpace(Protocol):
    """The token-level seam used by attacks.

    Callers need to know which ids may replace which other ids, which ids are
    special, and a stable identity for the adversarial cache. They do not need
    to know the internals of the HuggingFace BPE tokenizer.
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


def build_tokenizer(cfg: ModelConfig, *, local_files_only: bool = False) -> Any:
    """Build the tokenizer of the pinned DNABERT-2 checkpoint."""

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

    vocab = getattr(tokenizer, "get_vocab", None)
    vocab_hash = ""
    if callable(vocab):
        vocab_hash = hashlib.sha256(
            json.dumps(dict(vocab()), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    identity = f"hf:{model_id or 'unknown'}@{revision or 'main'}:{vocab_hash}"
    return HFTokenSpace(tokenizer=tokenizer, identity=identity)
