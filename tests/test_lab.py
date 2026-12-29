from pathlib import Path

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.balanced import prompt
from telco.lab import Prefix, placement, replay, restore, rotate


def test_cyclic_controls_keep_semantics() -> None:
    q = ChallengeQuestion("q", "Which value?", dict(zip("ABCD", ("x", "y", "z", "w"), strict=True)))
    assert {rotate(q, i).options["A"] for i in range(4)} == set(q.options.values())
    for i in range(4):
        assert restore(q, rotate(q, i), "B") == "ABCD"[(i + 1) % 4]
    with pytest.raises(ValueError):
        rotate(q, 4)
    tf = ChallengeQuestion("t", "Is the value valid?", {})
    assert rotate(tf, 1) == tf and restore(tf, tf, "FALSE") == "FALSE"


def test_reorder_instruction_only_and_restrict_trials() -> None:
    q = ChallengeQuestion("q", "Which value?", {"A": "1", "B": "2"})
    hits = [SearchResult("A sample has value 2.", 0, {}, "Rel-19/file::1")]
    a = prompt(q, hits, 4096)
    b = placement(prompt)(q, hits, 4096)
    assert a.input_prompt != b.input_prompt and b.input_prompt.startswith("Letter only.")
    assert sorted(a.input_prompt.split()) == sorted(b.input_prompt.split())
    with pytest.raises(ValueError):
        placement(prompt)(q, hits, 2)
    assert Prefix(lambda _: hits * 8)("text") == hits * 5
    with pytest.raises(ValueError):
        replay(Path("blind"), Path("."), Path("."), prompt, 1, False)


def test_layout_avoids_trailing_newlines_trimmed_by_chat_template() -> None:
    from open_telco_rag.challenge.prompt import Prompt

    def original(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        text = "Passages:\nText\n\nQuestion: Claim\n\nTRUE or FALSE?"
        return Prompt([{"role": "user", "content": text}], text, 14, 1)

    out = placement(original)(ChallengeQuestion("q", "Claim", {}), [], 4096)
    assert out.input_prompt.strip() == out.input_prompt
