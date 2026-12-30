from dataclasses import replace

import pytest

from telco.trial24 import Score, choose


def test_strict_public_budget_and_balanced_development() -> None:
    a = Score("plain", 93, 93, 91, 9500, 9000, 9000)
    b = Score("pairs", 92, 91, 88, 9400, 9480, 9300)
    c = Score("focus", 92, 91, 88, 9300, 9300, 9100)
    d = Score("lean", 93, 89, 84, 9100, 9200, 9050)
    assert choose([a, b, c, d]) == c
    assert choose([replace(a, total=9499), b, c, d]).mode == "plain"
    with pytest.raises(ValueError):
        choose([a, b, c, replace(d, both=94)])
    with pytest.raises(ValueError):
        choose([a, b, b, d])
