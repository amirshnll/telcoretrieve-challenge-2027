import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens

from telco.polarity import emit
from telco.precision19 import Precision, order, runset, window


def test_precision() -> None:
    q = ChallengeQuestion("xx", "What is the timer?", {"A": "10 ms", "B": "20 ms"})
    line = "First observation. " * 28 + "The timer must not exceed 10 ms."
    assert "must not exceed 10 ms" in window(q, line, 18)
    p = emit(q, line, "Letter only.", 4096)
    for k in order:
        mode = Precision(k)
        label, out = mode.reduce(q, "fallback", p, 4096)
        assert label == "clip" and "must not exceed 10 ms" in out.input_prompt
        assert count_tokens(out.input_prompt) < p.n_tokens
        assert mode.reduce(q, "pair", p, 4096) == ("keep", p)
        with pytest.raises(ValueError):
            mode.reduce(q, "fallback", p, 1)
    with pytest.raises(ValueError):
        Precision("bad")
    with pytest.raises(ValueError):
        window(q, "", 20)


def test_runs() -> None:
    assert runset("repeat", "wide")[0].old == "c19official"
    assert runset("transfer", "wide")[0].old == "extra19align"
    assert len(runset("history", "wide")) == 9
