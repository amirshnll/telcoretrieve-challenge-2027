from dataclasses import replace

import pytest

from telco.validation import Result
from telco.verify17 import adjust, contrasts, ensure_equal, partition, transitions


def case(key: str, right: bool) -> Result:
    return Result(
        key,
        "01",
        "dual",
        "tf",
        "TRUE",
        "TRUE" if right else "FALSE",
        100,
        1,
        1,
        True,
        "correct" if right else "generator",
    )


def test_adjust() -> None:
    assert adjust([0.08, 0.05]) == [0.10, 0.10]
    assert adjust([0.02, 0.82]) == [0.04, 0.82]
    with pytest.raises(ValueError):
        adjust([0.4])
    with pytest.raises(ValueError):
        adjust([0.2, -0.01])


def test_transitions() -> None:
    a, b = case("a", True), case("b", False)
    group = {"13": [a, b], "16": [case("a", False), b], "17": [a, case("b", True)]}
    assert transitions(group) == {"recoverable": 1, "restored": 1, "lost13": 0, "lost16": 0}
    assert partition(group, ["x", "y"])["y"]["17"]["correct"] == 1
    assert contrasts(group)["16"]["gained"] == 2
    with pytest.raises(ValueError):
        partition(group, ["x"])
    with pytest.raises(ValueError):
        transitions({"13": [a]})
    with pytest.raises(ValueError):
        transitions({**group, "17": [replace(a, key="z"), b]})


def test_equal() -> None:
    sample: dict[str, object] = {"answers": 0, "prompts": 0, "retrieval": 0}
    ensure_equal(sample, "q", "q")
    with pytest.raises(ValueError):
        ensure_equal(sample, "a", "b")
    with pytest.raises(ValueError):
        ensure_equal({**sample, "retrieval": 1}, "a", "a")
