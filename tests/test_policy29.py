import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.policy22 import compose
from telco.policy29 import Policy, refine
from telco.selective28 import Selective
from telco.verify19 import context


def test_mc_is_exactly_parent_and_mode_is_validated() -> None:
    q = Question("1", "Which value?", {"A": "20 ms", "B": "10 ms"})
    h = SearchResult(
        "A radio timer lasts 20 ms.", 0.0, {}, "Rel-19/23_series/23501-j00.md::otel-0.6b::2"
    )
    assert Policy("full").prepare(q, [h], 4096) == Selective("structured").prepare(q, [h], 4096)
    with pytest.raises(ValueError):
        Policy("bad")


def test_guard_scope_and_restore_only_full_source() -> None:
    q = Question("1", "The relay node must send a channel report before expiry.", {})
    raw = compose(q, "The relay node shall send a channel", "TRUE or FALSE?")
    line = "The relay node shall send a channel report before expiry unless barred."
    result, route = refine("scope", q, raw, (line,), 4096)
    assert route == "restore" and context(q, result.input_prompt) == line
    assert refine("scope", q, raw, (line,), raw.n_tokens)[0] == raw
    with pytest.raises(ValueError):
        refine("scope", q, raw, (line,), 1)


def test_same_subject_instruction_for_both_polarities() -> None:
    src = "After the timer expires, the AMF shall report the channel state."
    for actor in ("AMF", "UE"):
        q = Question(
            "1",
            f"In this procedure step, after the timer expires, the {actor} "
            "must report the channel state.",
            {},
        )
        raw = compose(q, src, "TRUE or FALSE?")
        prompt, route = refine("roles", q, raw, (src,), 4096)
        assert route == "actor" and q.question in prompt.input_prompt
        assert src in prompt.input_prompt and prompt.input_prompt.endswith("TRUE or FALSE?")
        assert prompt.n_tokens == count_tokens(prompt.input_prompt)


def test_protect_negation_and_conflicting_headings() -> None:
    src = "**Timer:** the duration of a radio procedure."
    q = Question("q", "Clock means the duration of a radio procedure.", {})
    raw = compose(q, src, "TRUE or FALSE?")
    changed, route = refine("labels", q, raw, (src,), 4096)
    assert route == "term" and src in changed.input_prompt
    assert refine("labels", q, raw, (src, src.replace("Timer", "Clock")), 4096)[0] == raw
    n = Question("n", "It is false that " + q.question, {})
    old = compose(n, src, "TRUE or FALSE?")
    assert refine("full", n, old, (src,), 4096)[0] == old


def test_source_pairs_must_preserve_key_order() -> None:
    src = "| Name | Rx |\n|---|---|\n| Alpha | 12 |\n| Beta | 34 |"
    q = Question("x", "The table lists 34 / 12 for Beta and Alpha respectively under Rx.", {})
    raw = compose(q, "Rx (Beta, Alpha): 34 / 12", "TRUE or FALSE?")
    result, route = refine("rows", q, raw, (src,), 4096)
    assert route == "rows" and "Beta: 34\nAlpha: 12" in result.input_prompt
    assert refine("rows", q, raw, (src, src.replace("12", "22")), 4096)[0] == raw
