from pathlib import Path

import pytest

from telco.report19 import Row, accuracy_table, draw, official_table


def test_charts(tmp_path: Path) -> None:
    rows = [
        Row(n, 180, 181, 179, 1610, 100.0, 98.0, 89.3, 1, 30)
        for n in ("17s", "18a", "19a", "19b", "19c")
    ]
    assert "90.0" in accuracy_table(rows)
    assert "98.00" in official_table(rows)
    file = tmp_path / "figure.png"
    draw(rows, file)
    assert file.stat().st_size > 10000
    with pytest.raises(ValueError):
        draw([], file)
    with pytest.raises(ValueError):
        Row("x", 230, 111, 125, 1552, 88.0, 97.0, 88.0, 2, 45)
    with pytest.raises(ValueError):
        Row("x", 120, 111, 125, 1552, 88.0, 97.0, 88.0, 2, 51)
