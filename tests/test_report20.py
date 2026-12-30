from dataclasses import replace
from pathlib import Path

import pytest

from telco.audit20 import LABELS
from telco.report20 import Row, draw, review

R = Row("20c", 99.25, 92, 84, 86, 170, 181, 1601, 30, 91, 22, 93.25)


def test_chart(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        replace(R, mean=0)
    with pytest.raises(ValueError):
        replace(R, first=51)
    with pytest.raises(ValueError):
        replace(R, same=156)
    with pytest.raises(ValueError):
        replace(R, history=1830)
    with pytest.raises(ValueError):
        draw([R], tmp_path / "p.png")
    rows = [replace(R, name=n) for n in LABELS]
    draw(rows, tmp_path / "p.png")
    assert (tmp_path / "p.png").stat().st_size > 10000
    html = review(rows)
    assert "99.25" in html and "20c" in html and "18a" in html and "91/155" in html


def test_labeled_rotations() -> None:
    from telco.report20 import placements

    row = {"attempts": 410, "correct": 387, "always": 83, "same": 286, "pairs": 310}
    groups = {k: row for k in LABELS}
    html = placements(groups)
    assert "387/410" in html and "83/100" in html
    with pytest.raises(ValueError):
        placements({"20b": row})
    with pytest.raises(ValueError):
        placements({**groups, "20c": {**row, "attempts": 409}})
