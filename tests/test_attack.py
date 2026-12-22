"""Contract tests for token-level FGSM/PGD and the adversarial cache (ADR-0010)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from darwin_ann.attack import (
    AttackContext,
    adversarial_input_ids,
    attack_cache_key,
    free_adversarial_tokens,
    l0_budget,
    run_attack,
    run_discrete_attack,
    run_fgsm_attack,
    run_pgd_attack,
)
from darwin_ann.tokenization import TokenSpace
from tests.support import encode

SEQUENCES = (
    "ACGTACGTACGTACGTACGTACGT",
    "ACGT-ACGTACGTACGTACGTACGA",
)


def _loader(tokenizer: Any, *, max_length: int = 30) -> list[dict[str, torch.Tensor]]:
    encodings = encode(tokenizer, list(SEQUENCES), max_length=max_length)
    return [
        {
            "input_ids": encodings["input_ids"],
            "attention_mask": encodings["attention_mask"],
            "labels": torch.tensor([0, 1], dtype=torch.long),
            "record_id": ["R0", "R1"],
            "guide_seq": ["ACGTACGTACGTACGTACGT", "TTTTACGTACGTACGTACGT"],
        }
    ]


def _context(
    tmp_path: Path,
    model: nn.Module,
    token_space: TokenSpace,
    *,
    model_hash: str = "model-hash",
    split_hash: str = "split-hash",
    max_length: int = 30,
    results_dir: Path | None = None,
    exp_id: str = "EXP-TEST",
) -> AttackContext:
    torch.manual_seed(0)
    return AttackContext(
        model=model,
        token_space=token_space,
        model_hash=model_hash,
        split_hash=split_hash,
        max_length=max_length,
        exp_id=exp_id,
        results_dir=results_dir or tmp_path / "adversarial",
    )


def test_l0_budget_rounds_down_but_never_below_one() -> None:
    assert l0_budget(0.10, 10) == 1
    assert l0_budget(0.10, 100) == 10
    assert l0_budget(0.05, 40) == 2
    assert l0_budget(0.01, 100) == 1
    assert l0_budget(0.0, 100) == 0
    assert l0_budget(0.10, 0) == 0


def test_attack_context_is_test_split_only(real_model, real_token_space) -> None:
    with pytest.raises(ValueError, match="split 'test'"):
        AttackContext(
            model=real_model,
            token_space=real_token_space,
            model_hash="m",
            split_hash="s",
            max_length=30,
            split_name="val",
        )


def test_fgsm_returns_typed_result_and_respects_the_l0_budget(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    context = _context(tmp_path, real_model, real_token_space)
    result = run_fgsm_attack(_loader(real_tokenizer), context, epsilon=0.10, seed=7)

    assert result.attack == "fgsm"
    assert result.iterations == 1
    assert result.seed == 7
    assert result.epsilon == 0.10
    assert result.from_cache is False
    assert result.n_examples == 2
    assert result.clean_logits.shape == result.adv_logits.shape == (2, 2)
    assert torch.equal(result.clean_preds, result.clean_logits.argmax(dim=-1))
    assert torch.equal(result.adv_preds, result.adv_logits.argmax(dim=-1))

    token_space = context.token_space
    candidates = torch.tensor(token_space.candidate_ids)

    changed = result.adv_input_ids != result.clean_input_ids
    eligible = result.attention_mask.bool() & torch.isin(result.clean_input_ids, candidates)
    assert bool((changed & ~eligible).sum() == 0)
    assert result.n_changed > 0

    for row in range(result.n_examples):
        assert changed[row].sum() <= l0_budget(0.10, int(eligible[row].sum()))
        for position in range(result.adv_input_ids.shape[1]):
            before = int(result.clean_input_ids[row, position])
            after = int(result.adv_input_ids[row, position])
            if token_space.is_special(before):
                assert after == before
            if after != before:
                assert after in token_space.candidate_ids


def test_fgsm_preserves_specials_and_unknown_tokens(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    context = _context(tmp_path, real_model, real_token_space)
    result = run_fgsm_attack(_loader(real_tokenizer), context, epsilon=0.10, seed=3)

    token_space = context.token_space
    specials = torch.tensor(
        [token_space.is_special(int(token)) for token in result.clean_input_ids.flatten()]
    ).reshape(result.clean_input_ids.shape)
    # The gap in the second sequence tokenizes as [UNK], a special token.
    assert bool(specials.any())
    assert torch.equal(result.adv_input_ids[specials], result.clean_input_ids[specials])


def test_fgsm_is_deterministic(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    tokenizer = real_tokenizer
    first = run_fgsm_attack(
        _loader(tokenizer),
        _context(tmp_path / "a", real_model, real_token_space),
        epsilon=0.10,
        seed=11,
    )
    second = run_fgsm_attack(
        _loader(tokenizer),
        _context(tmp_path / "b", real_model, real_token_space),
        epsilon=0.10,
        seed=11,
    )

    assert torch.equal(first.adv_input_ids, second.adv_input_ids)
    assert torch.equal(first.adv_logits, second.adv_logits)


def test_fgsm_cache_is_write_once_and_reused(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    tokenizer = real_tokenizer
    context = _context(tmp_path, real_model, real_token_space)
    first = run_fgsm_attack(_loader(tokenizer), context, epsilon=0.10, seed=5)

    artifact = context.results_dir / f"{first.cache_key}.pt"
    manifest_path = context.results_dir / f"{first.cache_key}.json"
    assert artifact.exists()
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["cache_key"] == first.cache_key
    assert manifest["n_examples"] == first.n_examples
    assert manifest["attack"] == "fgsm"

    second = run_fgsm_attack(_loader(tokenizer), context, epsilon=0.10, seed=5)
    assert second.from_cache is True
    assert second.runtime_s == 0.0
    assert torch.equal(first.adv_input_ids, second.adv_input_ids)
    assert torch.equal(first.adv_logits, second.adv_logits)


def test_cache_key_covers_provenance_and_attack_matrix(
    tmp_path: Path, real_model, real_token_space
) -> None:
    base = _context(tmp_path, real_model, real_token_space)
    key = attack_cache_key(base, attack="fgsm", epsilon=0.10, iterations=1, seed=1)

    assert key == attack_cache_key(base, attack="fgsm", epsilon=0.10, iterations=1, seed=1)
    for other in (
        _context(tmp_path, real_model, real_token_space, model_hash="other"),
        _context(tmp_path, real_model, real_token_space, split_hash="other"),
        _context(tmp_path, real_model, real_token_space, max_length=31),
    ):
        assert attack_cache_key(other, attack="fgsm", epsilon=0.10, iterations=1, seed=1) != key
    assert attack_cache_key(base, attack="fgsm", epsilon=0.05, iterations=1, seed=1) != key
    assert attack_cache_key(base, attack="fgsm", epsilon=0.10, iterations=1, seed=2) != key
    assert attack_cache_key(base, attack="pgd", epsilon=0.10, iterations=2, seed=1) != key


def test_cache_is_shared_across_exp_ids(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    tokenizer = real_tokenizer
    first_context = _context(tmp_path, real_model, real_token_space, exp_id="EXP-A")
    run_fgsm_attack(_loader(tokenizer), first_context, epsilon=0.10, seed=5)

    second_context = _context(tmp_path, real_model, real_token_space, exp_id="EXP-B")
    reused = run_fgsm_attack(_loader(tokenizer), second_context, epsilon=0.10, seed=5)
    assert reused.from_cache is True


def test_tampered_cache_is_rejected(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    tokenizer = real_tokenizer
    context = _context(tmp_path, real_model, real_token_space)
    result = run_fgsm_attack(_loader(tokenizer), context, epsilon=0.10, seed=5)

    artifact = context.results_dir / f"{result.cache_key}.pt"
    artifact.write_bytes(b"not-a-torch-artifact")

    with pytest.raises(ValueError, match="no coincide con su manifiesto"):
        run_fgsm_attack(_loader(tokenizer), context, epsilon=0.10, seed=5)


def test_incomplete_cache_is_rejected(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    context = _context(tmp_path, real_model, real_token_space)
    key = attack_cache_key(context, attack="fgsm", epsilon=0.10, iterations=1, seed=5)
    context.results_dir.mkdir(parents=True)
    (context.results_dir / f"{key}.pt").write_bytes(b"orphan")

    with pytest.raises(ValueError, match="incompleta"):
        run_fgsm_attack(_loader(real_tokenizer), context, epsilon=0.10, seed=5)


def test_pgd_is_deterministic_and_stays_in_the_l0_ball(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    tokenizer = real_tokenizer
    first_context = _context(tmp_path / "a", real_model, real_token_space)
    second_context = _context(tmp_path / "b", real_model, real_token_space)
    first = run_pgd_attack(_loader(tokenizer), first_context, epsilon=0.10, iterations=3, seed=9)
    second = run_pgd_attack(_loader(tokenizer), second_context, epsilon=0.10, iterations=3, seed=9)

    assert first.attack == "pgd"
    assert first.iterations == 3
    assert torch.equal(first.adv_input_ids, second.adv_input_ids)
    assert torch.equal(first.adv_logits, second.adv_logits)

    candidates = torch.tensor(first_context.token_space.candidate_ids)
    eligible = first.attention_mask.bool() & torch.isin(first.clean_input_ids, candidates)
    for row in range(first.n_examples):
        changed = first.adv_input_ids[row] != first.clean_input_ids[row]
        assert int(changed.sum()) <= l0_budget(0.10, int(eligible[row].sum()))


def test_pgd_with_one_iteration_matches_fgsm(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    tokenizer = real_tokenizer
    fgsm = run_fgsm_attack(
        _loader(tokenizer),
        _context(tmp_path / "f", real_model, real_token_space),
        epsilon=0.10,
        seed=4,
    )
    pgd = run_pgd_attack(
        _loader(tokenizer),
        _context(tmp_path / "p", real_model, real_token_space),
        epsilon=0.10,
        iterations=1,
        seed=4,
    )

    assert torch.equal(fgsm.adv_input_ids, pgd.adv_input_ids)


def test_run_attack_rejects_invalid_configurations(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    context = _context(tmp_path, real_model, real_token_space)
    loader = _loader(real_tokenizer)

    with pytest.raises(ValueError, match="iterations"):
        run_attack(loader, context, attack="fgsm", epsilon=0.1, iterations=2, seed=1)
    with pytest.raises(ValueError, match="attack"):
        run_attack(loader, context, attack="bim", epsilon=0.1, iterations=1, seed=1)
    with pytest.raises(ValueError, match="epsilon"):
        run_attack(loader, context, attack="fgsm", epsilon=1.5, iterations=1, seed=1)
    with pytest.raises(ValueError, match="iterations"):
        run_pgd_attack(loader, context, epsilon=0.1, iterations=0, seed=1)


def test_adversarial_input_ids_respects_the_l0_budget_and_specials(
    real_model, real_tokenizer, real_token_space
) -> None:
    tokenizer = real_tokenizer
    batch = _loader(tokenizer)[0]
    model = real_model
    token_space = real_token_space

    perturbed = adversarial_input_ids(
        model,
        batch["input_ids"],
        batch["attention_mask"],
        batch["labels"],
        token_space,
        attack="fgsm",
        epsilon=0.1,
        device="cpu",
    )

    assert perturbed.shape == batch["input_ids"].shape
    eligible = batch["attention_mask"].sum(dim=1)
    budget = torch.floor(0.1 * eligible).clamp(min=1).long()
    changed = (perturbed != batch["input_ids"]).sum(dim=1)
    assert (changed <= budget).all()
    padding = batch["input_ids"] == token_space.pad_token_id
    assert torch.equal(perturbed[padding], batch["input_ids"][padding])
    non_candidates = ~torch.isin(batch["input_ids"], torch.tensor(token_space.candidate_ids))
    assert torch.equal(perturbed[non_candidates], batch["input_ids"][non_candidates])


def test_adversarial_input_ids_is_deterministic_and_supports_pgd(
    real_model, real_tokenizer, real_token_space
) -> None:
    tokenizer = real_tokenizer
    batch = _loader(tokenizer)[0]
    model = real_model
    token_space = real_token_space

    first = adversarial_input_ids(
        model,
        batch["input_ids"],
        batch["attention_mask"],
        batch["labels"],
        token_space,
        attack="pgd",
        epsilon=0.05,
        iterations=2,
        device="cpu",
    )
    second = adversarial_input_ids(
        model,
        batch["input_ids"],
        batch["attention_mask"],
        batch["labels"],
        token_space,
        attack="pgd",
        epsilon=0.05,
        iterations=2,
        device="cpu",
    )

    assert torch.equal(first, second)


def test_adversarial_input_ids_rejects_invalid_settings(
    real_model, real_tokenizer, real_token_space
) -> None:
    tokenizer = real_tokenizer
    batch = _loader(tokenizer)[0]
    model = real_model
    token_space = real_token_space

    with pytest.raises(ValueError, match="fgsm"):
        adversarial_input_ids(
            model,
            batch["input_ids"],
            batch["attention_mask"],
            batch["labels"],
            token_space,
            attack="fgsm",
            epsilon=0.1,
            iterations=2,
        )
    with pytest.raises(ValueError, match="attention_mask"):
        adversarial_input_ids(
            model,
            batch["input_ids"],
            batch["attention_mask"][:, :-1],
            batch["labels"],
            token_space,
            epsilon=0.1,
        )


def test_free_adversarial_tokens_is_a_bounded_deterministic_trajectory(
    real_model, real_tokenizer, real_token_space
) -> None:
    tokenizer = real_tokenizer
    batch = _loader(tokenizer)[0]
    model = real_model
    token_space = real_token_space

    first = free_adversarial_tokens(
        model,
        batch["input_ids"],
        batch["attention_mask"],
        batch["labels"],
        token_space,
        epsilon=0.1,
        steps=3,
        seed=5,
        device="cpu",
    )
    second = free_adversarial_tokens(
        model,
        batch["input_ids"],
        batch["attention_mask"],
        batch["labels"],
        token_space,
        epsilon=0.1,
        steps=3,
        seed=5,
        device="cpu",
    )

    assert 1 <= len(first) <= 3
    assert len(first) == len(second)
    eligible = batch["attention_mask"].sum(dim=1)
    budget = torch.floor(0.1 * eligible).clamp(min=1).long()
    for step in first:
        changed = (step != batch["input_ids"]).sum(dim=1)
        assert (changed <= budget).all()
        non_candidates = ~torch.isin(batch["input_ids"], torch.tensor(token_space.candidate_ids))
        assert torch.equal(step[non_candidates], batch["input_ids"][non_candidates])
    for left, right in zip(first, second, strict=True):
        assert torch.equal(left, right)


def test_free_adversarial_tokens_requires_two_steps(
    real_model, real_tokenizer, real_token_space
) -> None:
    tokenizer = real_tokenizer
    batch = _loader(tokenizer)[0]
    model = real_model

    with pytest.raises(ValueError, match="steps"):
        free_adversarial_tokens(
            model,
            batch["input_ids"],
            batch["attention_mask"],
            batch["labels"],
            real_token_space,
            epsilon=0.1,
            steps=1,
        )


def test_discrete_attack_keeps_protected_positions(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    tokenizer = real_tokenizer
    loader = _loader(tokenizer)
    context = replace(_context(tmp_path, real_model, real_token_space), protected_positions=(1, 2))

    result = run_discrete_attack(loader, context, epsilon=0.2, seed=1)

    for position in (1, 2):
        assert torch.equal(result.adv_input_ids[:, position], result.clean_input_ids[:, position])


def test_discrete_attack_cache_key_covers_protected_positions(
    tmp_path: Path, real_model, real_token_space
) -> None:
    context = _context(tmp_path, real_model, real_token_space)

    base = attack_cache_key(context, attack="discrete", epsilon=0.1, iterations=1, seed=1)
    protected = attack_cache_key(
        replace(context, protected_positions=(1,)),
        attack="discrete",
        epsilon=0.1,
        iterations=1,
        seed=1,
    )

    assert base != protected


def test_attack_context_validates_protected_positions(
    tmp_path: Path, real_model, real_token_space
) -> None:
    context = _context(tmp_path, real_model, real_token_space)

    with pytest.raises(ValueError, match="duplicados"):
        replace(context, protected_positions=(1, 1))
    with pytest.raises(ValueError, match="fuera de rango"):
        replace(context, protected_positions=(999,))


def test_discrete_attack_rejects_multiple_iterations(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    loader = _loader(real_tokenizer)
    context = _context(tmp_path, real_model, real_token_space)

    with pytest.raises(ValueError, match="discrete"):
        run_attack(loader, context, attack="discrete", epsilon=0.1, iterations=2, seed=1)


def test_attack_requires_record_identity_from_the_loader(
    tmp_path: Path, real_model, real_tokenizer, real_token_space
) -> None:
    loader = _loader(real_tokenizer)
    del loader[0]["record_id"]
    context = _context(tmp_path, real_model, real_token_space)

    with pytest.raises(ValueError, match="record_id"):
        run_attack(loader, context, attack="fgsm", epsilon=0.1, iterations=1, seed=1)
