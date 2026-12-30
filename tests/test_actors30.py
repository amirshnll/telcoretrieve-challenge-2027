from dataclasses import replace

import pytest

from telco.actors30 import candidates, claim
from telco.synthesis import Fact


def test_only_development_procedures_and_unique_documents() -> None:
    f = Fact(
        "1",
        "23.501",
        "sequence",
        "Upon activation, the @ shall send a message to the AF.",
        "UE",
        "Upon activation, the UE shall send a message to the AF.",
    )
    valid = candidates(
        [f, f, replace(f, spec="33.501", doc="2"), replace(f, kind="rule", doc="3")],
        {f.family},
        set(),
        1,
    )
    assert valid == [f]
    with pytest.raises(ValueError):
        candidates([f], {f.family}, {f.doc}, 1)
    a, b = claim(f, "AF")
    assert a.answer == "TRUE" and b.answer == "FALSE"
    assert a.question.replace("the UE", "the AF") == b.question
    with pytest.raises(ValueError):
        claim(f, f.value)
