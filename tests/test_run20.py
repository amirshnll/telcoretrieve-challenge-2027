from dataclasses import replace

import pytest

from telco.run20 import Option, choose, combine, gate, plan


def test_filter() -> None:
    a = Option("contrast-front", 190, 88, 194, 198, 161, 9900)
    b = replace(a, mode="scope-last", tf=192, stable=179)
    assert choose([a, b]) == b
    assert choose([a, replace(b, tokens=10000)]) == a
    assert choose([a, replace(b, mc=160)]) == a
    with pytest.raises(ValueError):
        choose([a, a])
    with pytest.raises(ValueError):
        choose([replace(a, tokens=10000)])
    with pytest.raises(ValueError):
        choose([replace(a, stable=201)])
    with pytest.raises(ValueError):
        combine("contrast-front", [], 9800)


def test_runs() -> None:
    mode = "scope-post"
    assert plan("official", mode)[0].old == ""
    assert plan("repeat", mode)[0].old == "p20official"
    assert plan("primary", mode)[0].old == "p20primary18a"
    assert plan("stress", mode)[0].bank == "p20bank/stress"
    assert len(plan("history", mode)) == 9
    assert plan("transfer", mode)[0].old == "extra19align"
    with pytest.raises(ValueError):
        plan("typo", mode)


def test_gate() -> None:
    assert gate(9999, 1, 1, 0, 0, True)
    assert not gate(10000, 1, 1, 0, 0, True)
    assert not gate(9999, 0, 1, 0, 0, True)
    assert not gate(9999, 1, 0, 0, 0, True)
    assert not gate(9999, 1, 1, -1, 0, True)
    assert not gate(9999, 1, 1, 0, -1, True)
    assert not gate(9999, 1, 1, 0, 0, False)
