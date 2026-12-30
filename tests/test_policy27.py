import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.binding27 import Binding
from telco.mapping21 import Layout
from telco.policy22 import compose
from telco.policy27 import Policy, revise


def test_identical_cue_for_affirmative_and_negative_cases() -> None:
    q = Question("one", "Timer means an interval.", {})
    layout = Layout.make(q, "front", "")
    raw = compose(q, "Timer means an interval.", "TRUE or FALSE?")
    for value in ("Timer", "Timeout"):
        bound = Binding("term", "**Timer:** an interval.", "Timer", value)
        revised, route = revise("terms", layout, raw, bound, 4096)
        assert route == "term" and q.question in revised.input_prompt
        assert revised.input_prompt.endswith("Same term? TRUE or FALSE?")
        assert revised.n_tokens == count_tokens(revised.input_prompt)
        assert revise("fusion", layout, raw, bound, 4096)[0] == raw
        assert revise("terms", layout, raw, bound, raw.n_tokens)[0] == raw


def test_guard_large_and_missing_bindings() -> None:
    q = Question("x", "What is required?", {"A": "one", "B": "two"})
    layout = Layout.make(q, "alpha", "")
    raw = compose(layout.question, "body", "Letter only.")
    b = Binding("gap", "text " * 200, "one")
    for value in (b, None):
        assert revise("all", layout, raw, value, 4096)[0] == raw
    with pytest.raises(ValueError):
        Policy("unknown")


def test_fusion_is_exact_parent_policy_when_evidence_is_unchanged() -> None:
    from telco.policy25 import Policy as Parent

    q = Question("a", "The timer shall expire after 20 ms.", {})
    hit = SearchResult(q.question, 0.0, {}, "Rel-19/23_series/23501-j00.md::otel-0.6b::2")
    assert Policy("fusion").prepare(q, [hit], 4096) == Parent("focus").prepare(q, [hit], 4096)
