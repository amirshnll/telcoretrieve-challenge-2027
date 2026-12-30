from dataclasses import replace

import pytest

from telco.challenger20 import pick, runs, select
from telco.run20 import Option


def test_select() -> None:
    a = Option("safe-plain", 180, 85, 191, 191, 188, 9700)
    b = replace(a, mode="fields-cue", tf=186, stable=191)
    assert select([a, b]) == b
    assert select([a, replace(b, tokens=10000)]) == a
    assert select([a, replace(b, rotated=188)]) == a
    with pytest.raises(ValueError):
        select([a, a])
    with pytest.raises(ValueError):
        select([])
    with pytest.raises(ValueError):
        select([replace(a, mode="x")])


def test_runs() -> None:
    mode = "fields-verify"
    assert runs("repeat", mode)[0].old == "b20official"
    assert runs("primary", mode)[0].name == "b20primary"
    assert runs("primary", mode)[0].old == "p20primary18a"
    assert runs("stress", mode)[0].bank == "p20bank/stress"
    assert len(runs("history", mode)) == 9
    assert pick("tf", "safe") == "safe-plain"
    assert pick("rotate", "cue") == "safe-cue"
