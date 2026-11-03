"""Contract tests for mock/production tokenization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import pytest

from darwin_ann.config import ModelConfig
from darwin_ann.tokenization import (
    ACGTTokenSpace,
    CharTokenizer,
    HFTokenSpace,
    build_tokenizer,
    token_space_for,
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


def test_acgt_token_space_exposes_the_attack_seam() -> None:
    space = ACGTTokenSpace()

    assert space.candidate_ids == tuple(space.token_id(token) for token in "ACGT")
    assert space.identity.startswith("acgt:")
    assert space.identity == ACGTTokenSpace().identity
    assert space.is_special(space.cls_token_id)
    assert space.is_special(space.sep_token_id)
    assert not space.is_special(space.token_id("A"))
    assert not space.is_special(space.token_id("-"))


def test_token_space_identity_changes_with_the_vocabulary() -> None:
    first = ACGTTokenSpace()
    second = ACGTTokenSpace(
        vocab={
            "[PAD]": 0,
            "[CLS]": 1,
            "[SEP]": 2,
            "[UNK]": 3,
            "-": 8,
            "A": 7,
            "C": 6,
            "G": 5,
            "T": 4,
        }
    )

    assert first.identity != second.identity


def test_token_space_for_returns_the_mock_adapter() -> None:
    tokenizer = CharTokenizer()

    assert token_space_for(tokenizer) is tokenizer.token_space


class _FakeHFTokenizer:
    pad_token_id = 0
    unk_token_id = 3
    all_special_ids: ClassVar[list[int]] = [0, 1, 2, 3]

    def __init__(self, *, include_bases: bool = True) -> None:
        self.vocab = {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3}
        if include_bases:
            self.vocab.update({"A": 4, "C": 5, "G": 6, "T": 7})

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.vocab.get(token, self.unk_token_id)

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocab)

    def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
        reverse = {value: key for key, value in self.vocab.items()}
        specials = set(self.all_special_ids)
        return "".join(
            reverse.get(token_id, "?")
            for token_id in ids
            if not skip_special_tokens or token_id not in specials
        )


def test_hf_token_space_uses_single_base_tokens() -> None:
    space = token_space_for(_FakeHFTokenizer(), model_id="dnabert", revision="abc")

    assert isinstance(space, HFTokenSpace)
    assert space.candidate_ids == (4, 5, 6, 7)
    assert space.identity.startswith("hf:dnabert@abc:")
    assert space.is_special(0)
    assert not space.is_special(4)
    assert space.decode([1, 4, 5, 2]) == "AC"


def test_hf_token_space_rejects_a_tokenizer_without_base_tokens() -> None:
    with pytest.raises(ValueError, match="tokens base"):
        token_space_for(_FakeHFTokenizer(include_bases=False))
