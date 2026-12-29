import json
import sqlite3
from pathlib import Path
from unittest.mock import Mock

import pytest
from open_telco_rag.challenge.prompt import build_prompt
from open_telco_rag.types import SearchResult

from telco.diagnose import Dataset, diagnose
from telco.review import review
from telco.runner import Experiment


def sample(root: Path) -> Path:
    source = root / "questions.csv"
    source.write_text("ID,question,options\n01,The UE sends a request.,{}\n")
    (root / "answers.csv").write_text("ID,answer\n01,TRUE\n")
    (root / "provenance.jsonl").write_text(
        json.dumps(
            {
                "ID": "01",
                "doc": "Rel-19/gold",
                "evidence": "The UE sends a request.",
                "kind": "actor",
            }
        )
    )
    gen = Mock()
    gen.render.side_effect = lambda text: text
    gen.generate.return_value = "FALSE"
    folder = root / "candidate"
    folder.mkdir()
    search = Mock(return_value=[SearchResult("Other information.", 0, {}, "Rel-19/alt")])
    metrics = Experiment(search, gen, build_prompt).evaluate(source, folder, None)
    (folder / "metrics.json").write_text(json.dumps(metrics))
    return folder


def test_new_runs_store_raw_hits_and_review_writes_diagnostics(tmp_path: Path) -> None:
    folder = sample(tmp_path)
    assert json.loads((folder / "trace.jsonl").read_text())["retrieved_texts"] == [
        "Other information."
    ]
    score = review(tmp_path, folder)
    assert score["accuracy"] == 0
    out = folder / "diagnostics"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["groups"]["tf"]["error_count"]["retrieval"] == 1
    assert (out / "breakdown.png").read_bytes().startswith(b"\x89PNG")
    assert json.loads((out / "cases.jsonl").read_text())["outcome"] == "retrieval"
    diagnose(Dataset.load(tmp_path), folder, out, previous=folder)
    assert json.loads((out / "summary.json").read_text())["vs_previous"]["tf"]["changed"] == 0


def test_unlabelled_and_missing_provenance(tmp_path: Path) -> None:
    folder = sample(tmp_path)
    out = tmp_path / "report"
    public = Dataset.load(tmp_path / "questions.csv")
    diagnose(public, folder, out)
    result = json.loads((out / "summary.json").read_text())
    assert result["groups"]["tf"]["accuracy_pct"] is None
    assert result["groups"]["tf"]["mean_tokens"] > 0
    diagnose(Dataset.load(tmp_path / "questions.csv", tmp_path / "answers.csv"), folder, out)
    assert json.loads((out / "cases.jsonl").read_text())["outcome"] == "unknown"


def test_recover_alternate_passage_on_old_traces(tmp_path: Path) -> None:
    folder = sample(tmp_path)
    trace = folder / "trace.jsonl"
    row = json.loads(trace.read_text())
    row.pop("retrieved_texts", None)
    trace.write_text(json.dumps(row))
    db = tmp_path / "chroma.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.executescript("""
        CREATE TABLE embeddings(id INTEGER, embedding_id TEXT, segment_id TEXT);
        CREATE TABLE embedding_metadata(id INTEGER, key TEXT, string_value TEXT);
        INSERT INTO embeddings VALUES(1,'Rel-19/alt','only');
        INSERT INTO embedding_metadata VALUES(1,'chroma:document','The UE sends a request.');
        """)
    out = tmp_path / "report"
    diagnose(Dataset.load(tmp_path), folder, out, database=db)
    assert json.loads((out / "cases.jsonl").read_text())["outcome"] == "compression"
    diagnose(Dataset.load(tmp_path), folder, out, database=None)
    assert json.loads((out / "cases.jsonl").read_text())["outcome"] == "unknown"


def test_reject_label_mismatch_and_changed_questions(tmp_path: Path) -> None:
    folder = sample(tmp_path)
    labels = tmp_path / "answers.csv"
    for content in ["01,A", "01,TRUE\n01,FALSE", "wrong,TRUE"]:
        labels.write_text("ID,answer\n" + content + "\n")
        with pytest.raises(ValueError):
            Dataset.load(tmp_path)
    source = tmp_path / "questions.csv"
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum"):
        diagnose(Dataset.load(source), folder, tmp_path / "bad")
