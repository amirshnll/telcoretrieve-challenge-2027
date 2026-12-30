from pathlib import Path

import pytest

from telco.review17 import Entry, comparisons, draw, results


def test_invalid() -> None:
    with pytest.raises(ValueError):
        Entry("a", 0, 200, 101, 80, 40, 90)
    with pytest.raises(ValueError):
        Entry("a", 162, 160, 91, 71, 161, 91)
    with pytest.raises(ValueError):
        Entry("a", 162, 160, 91, 71, 141, float("nan"))


def test_dashboard(tmp_path: Path) -> None:
    rows = [Entry(v, 162, 165, 90, 72, 151, 92.0) for v in ("13", "16", "17", "17s")]
    assert "81.0%" in results(rows)
    assert "82.5%" in results(rows)
    assert "&lt;" in results([Entry("<", 162, 165, 90, 72, 151, 92.0)])
    out = tmp_path / "figure.png"
    draw(rows, [[0.75] * 4 for _ in range(5)], out)
    assert out.stat().st_size > 10000
    with pytest.raises(ValueError):
        draw(rows, [], out)
    assert "50%" in comparisons(["13", "16"], [("a", 2, [1, 2])])
    with pytest.raises(ValueError):
        comparisons(["13", "16"], [("a", 2, [3, 2])])
