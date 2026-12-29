from dataclasses import replace

import pytest

from telco.tradeoff12 import Point, approve, frontier, pick, refine


def test_pareto() -> None:
    x = Point(70, 9650, 87.6, 3)
    y = replace(x, tokens=9500, score=87.7)
    z = replace(x, tokens=9700, correct=71, score=88.3)
    v = replace(z, fp=4, correct=72, score=88.9)
    rows = {"guard": x, "safe": y, "lean": z}
    assert set(frontier(rows)) == {"safe", "lean"}
    assert pick(rows, x) == "lean"
    assert pick({**rows, "lean": v}, x) == "safe"
    with pytest.raises(ValueError):
        pick({"lean": v}, x)


def test_safety() -> None:
    x = Point(70, 9650, 87.6, 3)
    y = replace(x, correct=71, score=88.3)
    assert approve(y, [x, x, x], y, x, [0, 1, 2, 0])
    assert not approve(x, [x, y, x], x, x, [1, 1, 1, 0])
    assert not approve(y, [x, x, x], replace(y, fp=4), x, [1, 1, 1, 0])
    assert not approve(y, [x, x, x], y, x, [1, -1, 1, 0])
    with pytest.raises(ValueError):
        approve(y, [x], y, x, [])


def test_refine() -> None:
    x = Point(20, 800, 80, 2)
    y = replace(x, correct=21, score=81)
    assert refine([(x, y), (x, x)])
    assert not refine([(x, y), (y, x)])
    assert not refine([(x, x), (x, x)])
    with pytest.raises(ValueError):
        refine([])
