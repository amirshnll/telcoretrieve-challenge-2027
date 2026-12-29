import json
from pathlib import Path

import pytest

from telco.candidates import Candidate
from telco.ranking import Profile
from telco.sweep import Pool, Trial, evaluate, is_check, select


def trial() -> Trial:
    items = [Candidate(f"Rel-19/{i}", str(i), i + 1, 8 - i, 0.5) for i in range(8)]
    return Trial("q", items, {c.doc: 0.0 for c in items}, {"Rel-19/0"}, "field", False)


def test_weight_calibration_and_smaller_budget() -> None:
    a = Profile(1, 5, 0)
    b = Profile(0, 5, 0)
    c = Profile(1, 10, 0)
    assert evaluate([trial()], a).top == 1
    assert evaluate([trial()], b).five == 0
    assert select([evaluate([trial()], p) for p in (c, b, a)]).profile == a
    assert is_check("38.101-4") == is_check("38.101-1")
    with pytest.raises(ValueError):
        select([])


def test_no_labels_in_inference_cache_and_validate_digest(tmp_path: Path) -> None:
    source = tmp_path / "questions.csv"
    source.write_text("ID,question,options\n1,Question?,{}\n")
    path = tmp_path / "pool.jsonl"
    row = {"id": "1", "sha256": "wrong", "hits": []}
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        Pool.load(path, source)
    pool = Pool({"q": trial().items})
    ranked = pool.replay(Profile(1, 5, 0))
    assert ranked("q")[0].doc_id == "Rel-19/0"
    with pytest.raises(ValueError):
        ranked("another")
