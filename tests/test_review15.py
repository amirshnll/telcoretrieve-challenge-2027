from pathlib import Path

import pytest

from telco.review14 import Row
from telco.review15 import chart, delta


def test_chart_requires_complete_releases(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        chart([], [], tmp_path / "test.png")
    rows = [Row(str(i), 200, 170, 20000, 88.4) for i in range(9, 16)]
    output = tmp_path / "test.png"
    chart(rows, [(0.0, -1.0, 1.0)] * 6, output)
    assert output.read_bytes().startswith(b"\x89PNG")


def test_effect_format() -> None:
    assert delta(1.235) == "+1.24"
    assert delta(-2.6) == "-2.60"
