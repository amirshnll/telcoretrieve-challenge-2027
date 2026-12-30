from telco.bound22 import binding, choose, eligible
from telco.policy22 import Score


def test_binding() -> None:
    a = "If busy, the AMF shall not handle the request."
    assert binding(a, a.replace("AMF", "UE")) == ("AMF", "UE")
    assert binding(a, a.replace("If", "Unless")) is None
    assert binding(a, a.replace(" not", "")) is None
    assert binding(a, a.replace("shall", "has to")) == ("AMF", "AMF")
    assert binding("must send", "must send") is None


def test_quality() -> None:
    assert not eligible("gloss", "Description")
    assert not eligible("gloss", "NOTE 4")
    assert eligible("gloss", "mobile service")
    assert eligible("rule", "UE")


def test_choose() -> None:
    a = Score("roles", 44, 42, 9980)
    b = Score("paired", 43, 44, 9999)
    assert choose([a, b]) == b
    assert choose([a, Score("paired", 49, 49, 10000)]) == a


def test_budget_trade() -> None:
    from telco.blend22 import prefer

    a = Score("roles", 44, 42, 9976)
    b = Score("hybrid", 44, 42, 9917)
    assert prefer(a, b) == b
    assert prefer(a, Score("hybrid", 43, 42, 9720)) == a
    assert prefer(a, Score("hybrid", 44, 43, 10001)) == a
