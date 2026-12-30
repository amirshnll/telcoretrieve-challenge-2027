import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from telco.index30 import audit, changes


def prepare(path: Path, text: str) -> None:
    with closing(sqlite3.connect(path)) as db:
        db.execute("create table embeddings(id integer primary key,embedding_id text)")
        db.execute("create table embedding_metadata(id integer primary key,string_value text)")
        db.execute("insert into embeddings values(1,'doc')")
        db.execute("insert into embedding_metadata values(1,?)", (text,))
        db.commit()


def test_content_and_layout_are_distinguished(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for p in (a, b):
        prepare(p, "same")
    with closing(sqlite3.connect(b)) as db:
        db.execute("pragma user_version=1")
    assert changes(a, b)["different_pages"] == 1
    assert audit(a, b)["equal"] is True
    with closing(sqlite3.connect(b)) as db:
        db.execute("update embedding_metadata set string_value='other'")
        db.commit()
    with pytest.raises(ValueError):
        audit(a, b)


def test_refuse_empty_or_missing_store(tmp_path: Path) -> None:
    a = tmp_path / "db"
    a.touch()
    with pytest.raises(ValueError):
        audit(a, a)
    with pytest.raises(FileNotFoundError):
        changes(a, tmp_path / "missing")
