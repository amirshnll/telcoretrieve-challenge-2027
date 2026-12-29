import json
from pathlib import Path

import pytest

from telco.comparison import Comparison


def test_chart(tmp_path: Path) -> None:
    report = Comparison(Path("benchmarks"))
    chart = tmp_path / "comparison.png"
    report.draw(chart)
    assert chart.read_bytes().startswith(b"\x89PNG")
    for run in report.variants:
        folder = tmp_path / run
        folder.mkdir()
        (folder / "metrics.json").write_text(
            json.dumps({"dataset": "unlabelled", "questions_sha256": run})
        )
    with pytest.raises(ValueError):
        Comparison(tmp_path).draw(chart)
