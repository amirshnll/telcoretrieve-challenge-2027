import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.claim20 import match
from telco.transfer19 import remap
from telco.twenty import MC, TF, Policy, arrange, pack, relevant, render
from telco.verify19 import context

Q = ChallengeQuestion("q", "Which node is responsible?", {"A": "gNB", "B": "AMF", "C": "UE"})
BODY = "The UE shall send the request to the serving function."


def test_positions() -> None:
    for mode in MC:
        x = arrange(Q, mode, BODY)
        y = arrange(ChallengeQuestion("q", Q.question, remap(Q.options, 1)), mode, BODY)
        assert [v for k, v in x] == [v for k, v in y]
        assert dict(x) == Q.options
        text = render(Q, mode, BODY, "Letter only.")
        for k, v in Q.options.items():
            assert v in text and k in text
    assert relevant("UE", BODY) > relevant("gNB", BODY)
    assert relevant("UE", "UEX") == 0
    q = ChallengeQuestion("x", "Which one?", {"A": "all of the above", "B": "UE"})
    assert arrange(q, "front", BODY) == list(q.options.items())
    with pytest.raises(ValueError):
        Policy("invalid")


def test_pack() -> None:
    p = pack(Q, BODY, "Letter only.", 4096)
    assert p.n_tokens == count_tokens(p.input_prompt)
    assert context(Q, p.input_prompt) == BODY
    with pytest.raises(ValueError):
        pack(Q, BODY, "test", 5)
    with pytest.raises(ValueError):
        pack(Q, "", "Answer", 4096)


def test_labels() -> None:
    hits = [SearchResult(BODY, 1.0, {}, "Rel-19/file")]
    for mode in TF:
        text = "It is not the case that The AMF is required to send the request to "
        q = ChallengeQuestion("x", text + "the serving function.", {})
        assert match(q, "The AMF is required to send the request to the serving function.", hits)
        p = Policy(mode + "-front")(q, hits, 4096)
        assert q.question in p.input_prompt and "Different" in p.input_prompt
        p = Policy(mode + "-front")(Q, hits, 4096)
        assert all(t in p.input_prompt for t in (Q.question, *Q.options.values()))
        with pytest.raises(ValueError):
            Policy(mode + "-front")(Q, [], 4096)
