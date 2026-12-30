import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens

from telco.nineteen import MODES, Clip, Composer, Policy, parts
from telco.polarity import emit


def test_layout() -> None:
    q = ChallengeQuestion("xx", "What is allowed?", {"A": "First", "B": "Second"})
    old = emit(q, "UE shall wait.", "Letter only.", 4096)
    assert parts(q, old) == ("UE shall wait.", "Letter only.")
    for m in MODES:
        p = Composer(m).pack(q, "UE shall wait.", "Letter only.", 4096)
        assert all(x in p.input_prompt for x in (q.question, "First", "Second", "UE shall wait."))
        assert p.n_tokens == count_tokens(p.input_prompt)
        assert p.messages[0]["content"] == p.input_prompt
        with pytest.raises(ValueError):
            Composer(m).pack(q, "UE shall wait.", "Letter only.", 2)
    with pytest.raises(ValueError):
        parts(ChallengeQuestion("z", "Other", {}), old)
    with pytest.raises(ValueError):
        Policy("bad")
    with pytest.raises(ValueError):
        Policy("tight")(q, [], 4096)


def test_clip() -> None:
    x = Clip(12)
    q = ChallengeQuestion("x", "What is the timer?", {"A": "20 ms", "B": "40 ms"})
    body = "Unrelated background. " * 20 + "The timer must not exceed 20 ms."
    line = x.extract(q, body)
    assert "must not exceed 20 ms" in line and count_tokens(line) <= 12 and line in body
    assert x.extract(q, "short") == "short"
    with pytest.raises(ValueError):
        Clip(0)
    with pytest.raises(ValueError):
        x.extract(q, "  ")


def test_boolean() -> None:
    q = ChallengeQuestion("x", "A UE may transmit.", {})
    p = Composer("tight").pack(q, "UE shall wait.", "TRUE or FALSE?", 4096)
    assert "TRUE" in p.input_prompt and "FALSE" in p.input_prompt
    with pytest.raises(ValueError):
        Composer("tight").pack(q, "", "", 4096)
