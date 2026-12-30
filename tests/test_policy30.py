import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.policy22 import compose
from telco.policy29 import Policy as Base
from telco.policy30 import Policy, refine
from telco.verify19 import context


def test_mc_is_exactly_parent_and_mode_is_validated() -> None:
    q = Question("1", "Which value?", {"A": "20 ms", "B": "10 ms"})
    h = SearchResult(
        "A radio timer lasts 20 ms.", 0.0, {}, "Rel-19/23_series/23501-j00.md::otel-0.6b::2"
    )
    assert Policy("full").prepare(q, [h], 4096) == Base("bound").prepare(q, [h], 4096)
    with pytest.raises(ValueError):
        Policy("bad")


def test_distinguish_subject_from_similarly_named_recipient() -> None:
    src = "Upon registration, the NODE-C shall send a notification to the NODE-S."
    for actor in ("NODE-C", "NODE-S"):
        q = Question(
            "1",
            f"In this procedure step, upon registration, the {actor} "
            "must send a notification to the NODE-S.",
            {},
        )
        raw = compose(q, src, "Source entity: NODE-C. Same entity? TRUE or FALSE?")
        for mode in ("literal", "subject", "full"):
            prompt, route = refine(mode, q, raw, (src,), 4096, "actor")
            assert route == "actor" and q.question in prompt.input_prompt
            assert '"NODE-C"' in prompt.input_prompt and f'"{actor}"' in prompt.input_prompt
            assert context(q, prompt.input_prompt) == src
            assert prompt.n_tokens == count_tokens(prompt.input_prompt)
            assert prompt.input_prompt.endswith("TRUE or FALSE?")
        assert (
            refine("full", q, raw, (src, src.replace("NODE-C", "NODE-B")), 4096, "actor")[0] == raw
        )
        assert refine("full", q, raw, (src,), raw.n_tokens, "actor")[0] == raw
        with pytest.raises(ValueError):
            refine("literal", q, raw, (src,), 1, "actor")


def test_units_condition_and_multiple_values_are_guarded() -> None:
    line = "A timer for the radio procedure lasts 20 ms."
    q = Question("q", line.replace("20", "40"), {})
    p = compose(q, line, "Are [20 ms] and [40 ms] identical? TRUE or FALSE?")
    result, route = refine("full", q, p, (line,), 4096, "parent")
    assert (
        route == "quantity"
        and '"20 ms"' in result.input_prompt
        and '"40 ms"' in result.input_prompt
    )
    assert context(q, result.input_prompt) == line
    for other in (
        line.replace("radio", "signalling"),
        line.replace("ms", "MHz"),
        line.replace("20", "10 to 20"),
        "It is false that " + line,
    ):
        alt = Question("a", other, {})
        raw = compose(alt, line, "TRUE or FALSE?")
        assert refine("full", alt, raw, (line,), 4096, "parent")[0] == raw


def test_match_table_key_order_and_reject_ambiguity() -> None:
    src = "| Name | Rx |\n|---|---|\n| Alpha | 12 |\n| Beta | 34 |"
    for stem in (
        "The table lists 34 / 12 for Beta and Alpha respectively under Rx.",
        "For Beta and Alpha, the values in column Rx are 12 / 34, in that order.",
    ):
        q = Question("x", stem, {})
        raw = compose(q, "Rx (Beta, Alpha): 34 / 12", "TRUE or FALSE?")
        result, route = refine("full", q, raw, (src,), 4096, "parent")
        assert route == "rows" and '"34 / 12"' in result.input_prompt
        assert context(q, result.input_prompt) == context(q, raw.input_prompt)
        assert refine("full", q, raw, (src, src.replace("12", "22")), 4096, "parent")[0] == raw
        assert refine("base", q, raw, (src,), 4096, "parent")[0] == raw
