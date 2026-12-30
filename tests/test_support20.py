import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.guard20 import Guard
from telco.support20 import Support, choose_limit, compact, prepare
from telco.transfer19 import remap
from telco.verify19 import context

Q = ChallengeQuestion("R", "Who acts?", {"A": "gNB", "B": "AMF", "C": "UE"})
S = "The UE shall transmit the request to the serving function."
H = [SearchResult(S, 1.0, {}, "Rel-19/file")]


def test_budget() -> None:
    assert choose_limit({20: 9732, 22: 9980, 24: 10000}) == 22
    with pytest.raises(ValueError):
        choose_limit({20: 10000})
    with pytest.raises(ValueError):
        choose_limit({})
    with pytest.raises(ValueError):
        Support("invalid")
    assert prepare("history", "20")[0].name == "c20prev9"
    assert prepare("primary", "20")[0].old == "p20primary18a"
    assert prepare("repeat", "20")[0].old == "c20official"


def test_context() -> None:
    q = ChallengeQuestion("S", Q.question, remap(Q.options, 1))
    body = "Other functions may be present. " * 12 + S
    p = compact(Q, body, 23, 4096)
    r = compact(q, body, 23, 4096)
    assert context(Q, p.input_prompt) == context(q, r.input_prompt)
    for k, v in q.options.items():
        assert f"{k}. {v}" in r.input_prompt
    assert "UE" in context(q, r.input_prompt)
    with pytest.raises(ValueError):
        compact(q, body, 23, 3)
    tf = ChallengeQuestion("T", S, {})
    assert Support("20")(tf, H, 4096) == Guard("exact-plain")(tf, H, 4096)
    with pytest.raises(ValueError):
        Support("20")(Q, [], 4096)
