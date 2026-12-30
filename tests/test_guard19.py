import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens

from telco.guard19 import Guard, advanced, compress, focus
from telco.polarity import emit
from telco.runner19 import experiments


def test_adaptive() -> None:
    q = ChallengeQuestion("xx", "What is the timer?", {"A": "8 ms", "B": "10 ms"})
    body = "Background details. " * 31 + "The timer must not exceed 10 ms."
    for mode in advanced:
        g = Guard(mode)
        original = emit(q, body, "Letter only.", 4096)
        name, p = compress(g, q, "fallback", original, 4096)
        assert "not exceed 10 ms" in p.input_prompt and name == "clip"
        assert p.n_tokens < original.n_tokens
        assert p.input_prompt.endswith("Letter only.")
        assert compress(g, q, "pair", original, 4096)[1] == original
        with pytest.raises(ValueError):
            compress(g, q, "fallback", original, 1)
    assert len(experiments("three", "native")) == len(advanced)
    with pytest.raises(ValueError):
        Guard("wrong")


def test_focus() -> None:
    q = ChallengeQuestion("x", "What is the timer?", {"A": "4 s", "B": "10 ms"})
    line = "First observation. " * 12 + "The timer shall be 10 ms."
    excerpt = focus(q, line, 20)
    assert excerpt in line and count_tokens(excerpt) <= 20 and "10 ms" in excerpt
    assert focus(q, "The timer.", 30) == "The timer."
    with pytest.raises(ValueError):
        focus(q, "", 20)
