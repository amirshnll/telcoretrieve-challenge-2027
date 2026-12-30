from pathlib import Path

import pytest

from telco.review18 import Row, accuracy, draw, grid


def test_chart(tmp_path: Path) -> None:
    items = [Row(p, 185, 180, 171, 117.0, 90.0, 95.0, 90) for p in ("16", "17s", "18")]
    assert "92.5%" in grid(items)
    assert accuracy(35, 40) == "87.5%"
    with pytest.raises(ValueError):
        accuracy(41, 40)
    with pytest.raises(ValueError):
        Row("18", 185, 180, 187, 115.0, 80.0, 90.0, 98)
    with pytest.raises(ValueError):
        Row("18", 185, 180, 171, 115.0, 93.0, 97.0, 98)
    path = tmp_path / "chart.png"
    with pytest.raises(ValueError):
        draw(items, [], path)
    draw(items, [[36, 37, 39]] * 5, path)
    assert path.stat().st_size > 10000
