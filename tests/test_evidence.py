import json
import sqlite3
from pathlib import Path

import pytest

from telco.evidence import EvidenceAudit


def test_evidence_rank(tmp_path: Path) -> None:
    db = tmp_path / "doc.db"
    with sqlite3.connect(db) as conn:
        conn.execute("create table bm25_index(doc_id text)")
        conn.executemany("insert into bm25_index values (?)", [("doc1",), ("doc2",)])
    trace = tmp_path / "trace.jsonl"
    trace.write_text('{"id":"1","evidence":["a","doc1"]}\n{"id":"2","evidence":["a"]}\n')
    report = EvidenceAudit(db).measure(trace)
    assert report == {"count": 2, "hit_at_1": 0.0, "hit_at_5": 0.5, "mrr_at_5": 0.25}
    trace.write_text(json.dumps({"id": "4", "evidence": []}))
    with pytest.raises(ValueError):
        EvidenceAudit(db).measure(trace)
    trace.write_text("")
    with pytest.raises(ValueError):
        EvidenceAudit(db).measure(trace)
