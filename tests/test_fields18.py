from random import Random

from telco.fields18 import extract, pair, verify_row
from telco.fresh import Example
from telco.synthesis import Fact


def test_rows() -> None:
    text = (
        "| Parameter | Type | Mandatory |\n| --- | --- | --- |\n"
        "| validWord | Small | Yes |\n| otherKey | Large | No |"
    )
    items = list(extract("x", "23.501", "TS", text))
    assert len(items) == 4
    a = next(x for x in items if x.fact.value == "Small")
    assert a.local == ("Large",)
    assert a.fact.evidence == "| validWord | Small | Yes |"
    assert verify_row(a.fact, text) == {"Small"}
    assert verify_row(a.fact, text.replace("Small", "Large")) == {"Large"}
    assert not list(extract("d", "23.501", "TS", text.replace("validWord", "otherKey")))
    assert not list(extract("d", "23.501", "TS", "just text"))
    assert not verify_row(Fact("d", "23.501", "field", "bad", "a", "b"), text)


def test_pair_without_table_number() -> None:
    f = Fact(
        "d", "23.501", "field", 'Row "sessionId", column "Type"', "String", "| sessionId | String |"
    )
    x = Example(f, ("Integer", "Object", "Array", "Boolean"))
    for n, key in [(0, "FALSE"), (0, "TRUE"), (5, "C"), (3, "B")]:
        result = pair(x, n, key, 0, Random(9))
        assert result.a.answer == result.b.answer == key
        assert result.a.question != result.b.question
        if n:
            assert result.a.options[key] == "String"
