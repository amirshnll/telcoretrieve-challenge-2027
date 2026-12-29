import sqlite3
from contextlib import closing
from pathlib import Path


class Documents:
    def __init__(self, db: Path) -> None:
        self.db = db.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(self.db, uri=True)) as conn:
            segments = conn.execute("SELECT DISTINCT segment_id FROM embeddings LIMIT 2").fetchall()
            if len(segments) != 1:
                raise ValueError("Expected one indexed collection")
            self.segment: str = segments[0][0]

    def read(self, ids: list[str]) -> list[str | None]:
        passages: list[str | None] = []
        with closing(sqlite3.connect(self.db, uri=True)) as conn:
            for doc in ids:
                row = conn.execute(
                    """SELECT m.string_value FROM embeddings e
                    CROSS JOIN embedding_metadata m ON m.id=e.id
                    WHERE e.segment_id=? AND e.embedding_id=? AND m.key='chroma:document'""",
                    (self.segment, doc),
                ).fetchone()
                passages.append(row[0] if row else None)
        return passages
