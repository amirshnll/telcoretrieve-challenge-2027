from dataclasses import replace
from random import Random

import pytest

from telco.contrast29 import create
from telco.stress29 import alternate, analyze, breakdown
from telco.stress30 import check_pairs, files
from telco.synthesis import Fact


def test_disjoint_rewording_of_claims_and_blocked_stem() -> None:
    f = Fact(
        "d",
        "23.501",
        "number",
        "The timer shall run for @.",
        "20 ms",
        "The timer shall run for 20 ms.",
    )
    a, b = create(f, (), 1, Random(9))
    x, y = alternate(f, (), [a.question, b.question], Random(9))
    assert x.question != a.question and y.question != b.question
    assert (x.answer, y.answer) == ("TRUE", "FALSE")
    with pytest.raises(ValueError):
        alternate(f, (), [create(f, (), i, Random(9))[0].question for i in range(3)], Random(9))


def test_opposite_claims_are_reported_as_pairs() -> None:
    a = [True, False, True, False]
    b = [True, False, False, True]
    assert breakdown(a, b) == {"both": 1, "neither": 1, "only_true": 1, "only_false": 1}
    change = analyze(a, b, [True] * 4, b)
    assert change["gained"] == 1 and change["lost"] == 0
    with pytest.raises(ValueError):
        breakdown(a, b[:-1])
    with pytest.raises(ValueError):
        analyze(a, b, a[:-1], b[:-1])


def test_table_stress_retains_the_original_fact() -> None:
    f = Fact("d", "23.501", "pair", 'rows "Alpha" and "Beta" in "Bits"', "3 / 4", "ref")
    a, b = alternate(f, (), [], Random(1))
    assert a.fact == b.fact == f and "4 / 3" in b.question
    assert a.fact != replace(f, value="4 / 3")


def test_previous_contrasts_stay_immutable() -> None:
    for label in ("28s", "29", "30"):
        data, folder = files("previous", "positive", label)
        assert data.parent.name == "p29stress"
        assert folder.parent.name == ("p30stress" if label == "30" else "p29stress")
        assert files("fresh", "positive", label)[0].parent.name == "p30stress"
    for args in (("bad", "positive", "29"), ("previous", "x", "28s"), ("fresh", "positive", "31")):
        with pytest.raises(ValueError):
            files(*args)


def test_require_all_pairs_and_expose_true_losses() -> None:
    a = [True] * 200
    b = [False] + a[1:]
    assert check_pairs(a, b) == {
        "true": 200,
        "false": 199,
        "both": 199,
        "neither": 0,
        "only_true": 1,
        "only_false": 0,
    }
    with pytest.raises(ValueError):
        check_pairs(a[:-1], b[:-1])
