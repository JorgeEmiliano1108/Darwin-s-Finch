"""Contract tests for the DNABERT-2 tokenizer and the attack token space."""

from __future__ import annotations

from typing import Any

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from darwin_ann.config import ModelConfig
from darwin_ann.tokenization import HFTokenSpace, build_tokenizer, token_space_for


def test_tokenizer_pads_and_masks(real_tokenizer: Any) -> None:
    encodings = real_tokenizer(
        ["ACGT", "ACGT-"], max_length=10, padding="max_length", return_tensors="pt"
    )

    assert encodings["input_ids"].shape == (2, 10)
    assert encodings["attention_mask"].tolist() == [
        [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    ]
    assert int(encodings["input_ids"][0, -1]) == real_tokenizer.pad_token_id


def test_tokenizer_accepts_a_single_sequence(real_tokenizer: Any) -> None:
    encodings = real_tokenizer("ACGT", max_length=8, padding="max_length", return_tensors="pt")

    assert encodings["input_ids"].shape == (1, 8)


def test_tokenizer_truncates_but_keeps_specials(real_tokenizer: Any) -> None:
    ids = real_tokenizer("ACGTACGTACGT", max_length=4, truncation=True, padding=False)["input_ids"]

    assert len(ids) == 4
    assert ids[0] == real_tokenizer.cls_token_id
    assert ids[-1] == real_tokenizer.sep_token_id


def test_tokenizer_pads_dynamically_to_the_longest_sequence(real_tokenizer: Any) -> None:
    rows = real_tokenizer(["A", "ACG"], padding=True)["input_ids"]

    assert len(rows) == 2
    assert len(rows[0]) == len(rows[1]) == 4


def test_tokenizer_decodes_the_bases_back(real_tokenizer: Any) -> None:
    ids = real_tokenizer("ACGT")["input_ids"]

    decoded = real_tokenizer.decode(ids, skip_special_tokens=True)

    assert decoded.replace(" ", "") == "ACGT"


def test_build_tokenizer_returns_the_real_tokenizer() -> None:
    tokenizer = build_tokenizer(ModelConfig(), local_files_only=True)

    assert len(tokenizer) > 1000
    encoded = tokenizer("ACGT", max_length=8, padding="max_length", return_tensors="pt")
    assert encoded["input_ids"].shape == (1, 8)


def test_token_space_uses_single_base_tokens(real_tokenizer: Any, real_token_space) -> None:
    expected = tuple(real_tokenizer.convert_tokens_to_ids(token) for token in "ACGT")

    assert isinstance(real_token_space, HFTokenSpace)
    assert real_token_space.candidate_ids == expected
    assert real_token_space.identity.startswith("hf:")
    assert real_token_space.is_special(real_tokenizer.pad_token_id)
    assert not real_token_space.is_special(expected[0])
    encoded = real_tokenizer("AC", add_special_tokens=False)["input_ids"]
    assert real_token_space.decode(encoded).replace(" ", "") == "AC"


def test_token_space_identity_is_stable_for_the_same_vocabulary(
    real_tokenizer: Any,
) -> None:
    first = token_space_for(real_tokenizer, model_id="m", revision="r")
    second = token_space_for(real_tokenizer, model_id="m", revision="r")
    other = token_space_for(real_tokenizer, model_id="m", revision="other")

    assert first.identity == second.identity
    assert first.identity != other.identity


def test_token_space_rejects_a_tokenizer_without_base_tokens() -> None:
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "ACGT": 4}
    tiny = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )

    with pytest.raises(ValueError, match="tokens base"):
        token_space_for(tiny)
