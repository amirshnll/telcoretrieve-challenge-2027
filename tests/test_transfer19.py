from dataclasses import replace

import pytest

from telco.bank17 import Case
from telco.language17 import phrases, suffix
from telco.synthesis import Fact, Item
from telco.transfer19 import check_question, external, remap


def test_external() -> None:
    f = Fact("d", "23.001", "actor", "send the request", "UE", "The UE shall send the request.")
    a, b = [Item(f, x.replace("@", "AMF") + suffix(f), {}, "FALSE") for x in phrases(f, False, 0)]
    y = external(Case(a, b, "actor"), 2)
    assert "AMF" in y.question and y.answer == "FALSE"
    check_question(y)
    with pytest.raises(ValueError):
        external(Case(replace(a, answer="TRUE"), b, "actor"), 1)
    with pytest.raises(ValueError):
        check_question(replace(y, question="short"))


def test_remap() -> None:
    opts = {"A": "UE", "B": "AMF", "C": "gNB"}
    b = remap(opts, 2)
    assert b["A"] == "gNB" and set(b.values()) == set(opts.values())
    with pytest.raises(ValueError):
        remap(opts, 3)
    with pytest.raises(ValueError):
        remap({"A": "yes", "B": "yes"}, 1)


def test_rare_families() -> None:
    from collections import Counter

    from telco.transfer19 import frequent

    assert frequent(Counter({"23": 3, "24": 1})) == {"23": 3}
