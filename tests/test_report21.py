from dataclasses import replace

import pytest

from telco.report21 import Gate, Pairing, aggregate


def test_gate() -> None:
    g = Gate(9999, 155, 50, True, (0, 1, 0, 1, 0))
    assert g.passed()
    assert not replace(g, tokens=10000).passed()
    assert not replace(g, cyclic=154).passed()
    assert not replace(g, reverse=49).passed()
    assert not replace(g, repeat=False).passed()
    assert not replace(g, gains=(-1, 0, 0, 0, 1)).passed()
    assert not replace(g, gains=(1,)).passed()


def test_pairing() -> None:
    assert aggregate([True, False, False], [True, False, True]) == Pairing(3, 1, 1, 0, 1)
    with pytest.raises(ValueError):
        aggregate([True], [])
    with pytest.raises(ValueError):
        aggregate([], [])
