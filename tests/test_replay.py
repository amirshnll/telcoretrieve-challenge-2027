import json
import sqlite3
from pathlib import Path

import pytest

from telco.replay import Replay


def test_replay_preserves_the_original_ranking(tmp_path: Path) -> None:
    db = tmp_path / "chroma.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.executescript(
            "\n"
            "        CREATE TABLE embeddings(id INTEGER, embedding_id TEXT, segment_id TEXT);"
            "\n"
            "        CREATE TABLE embedding_metadata(id INTEGER, key TEXT, string_value "
            "TEXT);\n"
            "        INSERT INTO embeddings VALUES(1,'Rel-19/file1','first'),(2,"
            "'Rel-19/file2','first');\n"
            "        INSERT INTO embedding_metadata VALUES(1,'chroma:document','First.'),(2,"
            "'chroma:document','Second.');\n"
            "        "
        )
    trace = tmp_path / "trace.jsonl"
    trace.write_text(json.dumps({"id": "q", "evidence": ["Rel-19/file2", "Rel-19/file1"]}) + "\n")
    src = tmp_path / "questions.csv"
    src.write_text("ID,question,options\nq,Question?,{}\n")
    replay = Replay(db, trace, src)
    assert [r.text for r in replay("Question?")] == ["Second.", "First."]
    with pytest.raises(ValueError):
        replay("Changed question?")
    trace.write_text(json.dumps({"id": "q", "evidence": ["bad"]}) + "\n")
    with pytest.raises(ValueError):
        Replay(db, trace, src)("Question?")


def test_reject_ambiguous_chroma_segments(tmp_path: Path) -> None:
    db = tmp_path / "chroma.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.executescript("""
        CREATE TABLE embeddings(id INTEGER, embedding_id TEXT, segment_id TEXT);
        INSERT INTO embeddings VALUES(1,'Rel-19/file1','first'),(2,'Rel-19/file1','second');
        """)
    trace = tmp_path / "trace.jsonl"
    trace.write_text(json.dumps({"id": "q", "evidence": ["Rel-19/file1"]}) + "\n")
    src = tmp_path / "questions.csv"
    src.write_text("ID,question,options\nq,Question?,{}\n")
    with pytest.raises(ValueError):
        Replay(db, trace, src)
