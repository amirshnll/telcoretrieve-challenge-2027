import json
from pathlib import Path

import pytest

from telco.review import Trace, compare, isolate, review


def test_separate_sources() -> None:
    isolate({"23.123", "29.000"}, {"24.123"})
    with pytest.raises(ValueError):
        isolate({"23.123-2"}, {"23.123-1"})


def test_review_does_not_read_reference_until_after_prediction(tmp_path: Path) -> None:
    folder = tmp_path / "result"
    folder.mkdir()
    with pytest.raises(FileNotFoundError):
        review(tmp_path, folder)
    assert not (folder / "score.json").exists()


def test_pair_predictions(tmp_path: Path) -> None:
    for name, pred in (("a.csv", "A"), ("b.csv", "C")):
        (tmp_path / name).write_text(f"ID,input_prompt,answer\n1,text,{pred}\n2,text,B\n")
    ref = tmp_path / "answers.csv"
    ref.write_text("ID,answer\n1,C\n2,B\n")
    path = tmp_path / "provenance.jsonl"
    path.write_text(
        "\n".join(json.dumps({"ID": str(i), "doc": "Rel-19/x", "kind": "field"}) for i in [1, 2])
    )
    trace: list[Trace] = [{"id": str(i), "evidence": ["Rel-19/x"]} for i in [1, 2]]
    result = compare(tmp_path, tmp_path / "a.csv", trace)
    assert result["hit_at_1"] == 1.0 and result["field_correct"] == 1
    trace[0]["id"] = "bad"
    with pytest.raises(ValueError):
        compare(tmp_path, tmp_path / "a.csv", trace)
