import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion

from telco.factor17 import cross, effect, schedule
from telco.polarity import emit


def test_cross() -> None:
    q = ChallengeQuestion("q", "Is it valid?", {})
    a = emit(q, "Fact one", "Answer exactly", 4096)
    b = emit(q, "Fact two", "Yes?", 4096)
    assert cross(q, a, b, 4096) == emit(q, "Fact one", "Yes?", 4096)
    assert cross(q, b, a, 4096) == emit(q, "Fact two", "Answer exactly", 4096)
    assert cross(q, b, b, 4096) == b
    with pytest.raises(ValueError):
        cross(q, b, a, 1)
    with pytest.raises(ValueError):
        cross(ChallengeQuestion("x", "Wrong?", {}), a, b, 4096)


def test_schedule_and_effect() -> None:
    assert len({r.name for r in schedule()}) == 4
    assert effect(9, 8, 7, 5) == {"passage": -1, "instruction": -2, "interaction": -1, "total": -4}
    with pytest.raises(ValueError):
        effect(5, 2, -1, 1)
