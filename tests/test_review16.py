from pathlib import Path

import pytest

from telco.review14 import Row
from telco.review16 import chart, delta
from telco.verify16 import PHASES


def test_chart_is_complete_and_ordered(tmp_path: Path) -> None:
    rows = [Row(k, 200, 170, 21000, 88.4) for k in PHASES]
    out = tmp_path / "test.png"
    effects = [(0.1, -1.0, 1.0)] * 8
    with pytest.raises(ValueError):
        chart(rows, effects[:-1], out)
    with pytest.raises(ValueError):
        chart(rows[::-1], effects, out)
    with pytest.raises(ValueError):
        chart(rows, [(0.0, 1.0, -1.0)] * 8, out)
    chart(rows, effects, out)
    assert out.read_bytes().startswith(b"\x89PNG")
    assert delta(-2.6) == "-2.60"
