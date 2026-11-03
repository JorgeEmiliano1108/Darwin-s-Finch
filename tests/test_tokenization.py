"""Contract tests for mock/production tokenization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from darwin_ann.config import ModelConfig
from darwin_ann.tokenization import (
    ACGTTokenSpace,
    CharTokenizer,
    build_tokenizer,
)


def test_token_space_encodes_bases_gaps_and_specials() -> None:
    space = ACGTTokenSpace()

    ids = space.encode("ACGT-")

    assert ids[0] == space.cls_token_id
    assert ids[-1] == space.sep_token_id
    assert space.decode(ids) == "ACGT-"
    assert space.token_id("N") == space.unk_token_id
    assert space.vocab_size == 9


def test_token_space_rejects_incomplete_or_duplicate_vocab() -> None:
    with pytest.raises(ValueError, match="Faltan tokens"):
        ACGTTokenSpace(vocab={"A": 1})

    with pytest.raises(ValueError, match="únicos"):
        ACGTTokenSpace(
            vocab={
                "[PAD]": 0,
                "[CLS]": 1,
                "[SEP]": 1,
                "[UNK]": 3,
                "-": 4,
                "A": 5,
                "C": 6,
                "G": 7,
                "T": 8,
            }
        )


def test_char_tokenizer_pads_and_masks() -> None:
    tokenizer = CharTokenizer()

    encodings = tokenizer(["ACGT", "ACGT-"], max_length=10)

    assert encodings["input_ids"].shape == (2, 10)
    assert encodings["attention_mask"].tolist() == [
        [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
    ]
    assert int(encodings["input_ids"][0, -1]) == tokenizer.token_space.pad_token_id


def test_char_tokenizer_accepts_a_single_sequence() -> None:
    encodings = CharTokenizer()("ACGT", max_length=8)

    assert encodings["input_ids"].shape == (1, 8)


def test_char_tokenizer_truncates_but_keeps_specials() -> None:
    tokenizer = CharTokenizer()

    encoding = tokenizer("ACGTACGT", max_length=4)
    ids = encoding["input_ids"][0].tolist()

    assert len(ids) == 4
    assert ids[0] == tokenizer.token_space.cls_token_id
    assert ids[-1] == tokenizer.token_space.sep_token_id


def test_char_tokenizer_can_skip_special_tokens() -> None:
    tokenizer = CharTokenizer()

    encoding = tokenizer("ACGT", max_length=6, add_special_tokens=False)

    assert encoding["input_ids"][0].tolist() == [
        tokenizer.token_space.token_id("A"),
        tokenizer.token_space.token_id("C"),
        tokenizer.token_space.token_id("G"),
        tokenizer.token_space.token_id("T"),
        tokenizer.token_space.pad_token_id,
        tokenizer.token_space.pad_token_id,
    ]


def test_char_tokenizer_returns_lists_when_requested() -> None:
    encodings = CharTokenizer()(["ACGT"], max_length=4, return_tensors=None)

    assert isinstance(encodings["input_ids"], list)
    assert isinstance(encodings["attention_mask"], list)


def test_char_tokenizer_dynamic_padding() -> None:
    encodings = CharTokenizer()(["A", "ACG"], max_length=10, padding=False)

    assert encodings["input_ids"].shape == (2, 5)


def test_char_tokenizer_decodes_sequences() -> None:
    tokenizer = CharTokenizer()
    encodings = tokenizer("ACGT-", max_length=7)

    decoded = tokenizer.decode(encodings["input_ids"][0].tolist())

    assert decoded == "ACGT-"


def test_char_tokenizer_saves_vocabulary(tmp_path: Path) -> None:
    tokenizer = CharTokenizer()

    tokenizer.save_pretrained(tmp_path / "tokenizer")

    payload = json.loads((tmp_path / "tokenizer" / "vocab.json").read_text(encoding="utf-8"))
    assert payload["[CLS]"] == tokenizer.token_space.cls_token_id
    assert len(tokenizer) == 9


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_length": 0}, "max_length"),
        ({"padding": "longest"}, "padding"),
        ({"return_tensors": "np"}, "return_tensors"),
    ],
)
def test_char_tokenizer_rejects_unsupported_arguments(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        CharTokenizer()("ACGT", **kwargs)  # type: ignore[arg-type]


def test_char_tokenizer_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="vacío"):
        CharTokenizer()([])


def test_build_tokenizer_returns_mock_without_network(tmp_path: Path) -> None:
    tokenizer = build_tokenizer(ModelConfig(use_mock=True))

    assert isinstance(tokenizer, CharTokenizer)
    assert tokenizer("ACGT", max_length=8)["input_ids"].shape == (1, 8)
