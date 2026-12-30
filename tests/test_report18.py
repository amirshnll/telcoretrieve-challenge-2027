from pathlib import Path

import pytest

from telco.reliability import Record
from telco.report18 import Sample, confidence, draw, history_table, table_rows


def test_summary(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Sample("16", 181, 175, 179, 93.0, 104.0)
    rows = [Sample(p, 182, 179, 162, 91.0, 105.0) for p in ("16", "17s", "18")]
    assert "91.0%" in table_rows(rows)
    out = tmp_path / "test.png"
    draw(rows, rows, out)
    assert out.stat().st_size > 10000
    with pytest.raises(ValueError):
        draw([], rows, out)


def test_confidence() -> None:
    rows = [Record("q", "A", 0.7, 0.4), Record("z", "B", 0.53, 0.06)]
    assert confidence(rows, None)["narrow"] == 1
    assert "wrong" not in confidence(rows, None)
    assert confidence(rows, [True, False])["narrow_wrong"] == 1
    with pytest.raises(ValueError):
        confidence([], None)
    with pytest.raises(ValueError):
        confidence(rows, [True])
    with pytest.raises(ValueError):
        confidence([Record("q", "B", 0.4, 0.8)], None)


def test_history_table() -> None:
    row = {"16": 175, "17s": 180, "18": 184}
    report = history_table({str(i): row for i in range(9, 17)})
    assert "18a" in report and "184" in report
    with pytest.raises(ValueError):
        history_table({"9": row})
    with pytest.raises(ValueError):
        history_table({str(i): {"16": 175} for i in range(9, 17)})
