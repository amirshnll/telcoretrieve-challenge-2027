import argparse
import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
from open_telco_rag.challenge.questions import load_questions
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.focus import focused_prompt, grounded_prompt
from telco.generation import LabelGemma
from telco.monitor import Monitor, plot
from telco.retrieval import Hardware
from telco.runner import DATA, Experiment


class Replay:
    def __init__(self, db: Path, trace: Path, source: Path) -> None:
        self.db = db.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(self.db, uri=True)) as conn:
            segments = conn.execute("SELECT DISTINCT segment_id FROM embeddings LIMIT 2").fetchall()
            if len(segments) != 1:
                raise ValueError("Expected one indexed collection")
            self.segment: str = segments[0][0]
        self.ids: dict[str, list[str]] = {}
        for q, line in zip(load_questions(source), trace.read_text().splitlines(), strict=True):
            row = json.loads(line)
            if q.id != row["id"] or q.question in self.ids:
                raise ValueError("Invalid trace")
            self.ids[q.question] = row["evidence"]

    def __call__(self, query: str) -> list[SearchResult]:
        if query not in self.ids:
            raise ValueError("Query changed")
        hits: list[SearchResult] = []
        with closing(sqlite3.connect(self.db, uri=True)) as conn:
            for doc in self.ids[query]:
                if not doc.startswith("Rel-19/"):
                    raise ValueError(doc)
                row = conn.execute(
                    """SELECT m.string_value FROM embeddings e
                    CROSS JOIN embedding_metadata m ON m.id=e.id
                    WHERE e.segment_id=? AND e.embedding_id=? AND m.key='chroma:document'""",
                    (self.segment, doc),
                ).fetchone()
                if not row:
                    raise ValueError(doc)
                hits.append(SearchResult(row[0], 0.0, {}, doc))
        return hits


def replay(source: Path, previous: Path, folder: Path, grounded: bool = False) -> None:
    meta = json.loads((previous / "metrics.json").read_text())
    if meta["questions_sha256"] != sha256(source.read_bytes()).hexdigest():
        raise ValueError("Different question file")
    folder.mkdir()
    set_all_seeds(1234)
    start = perf_counter()
    with Monitor(folder):
        search = Replay(DATA / "db/chroma.sqlite3", previous / "trace.jsonl", source)
        device = Hardware.select(torch.cuda.device_count()).generation
        model = LabelGemma.load(DATA / "gemma", device)
        builder = grounded_prompt if grounded else focused_prompt
        report = Experiment(search, model, builder).evaluate(source, folder, None)
    rows = [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]
    tokens = [int(row["tokens"]) for row in rows]
    times = [float(row["generation_s"]) for row in rows]
    report.update(
        seconds=perf_counter() - start,
        seed=1234,
        engine="LabelGemma",
        retriever="Replay",
        source_run=previous.name,
        max_tokens=max(tokens),
        generation_s=sum(times),
        retrieval_s=sum(row["search_s"] for row in rows),
        dataset="unlabelled",
        builder=builder.__name__,
    )
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    plot(folder, tokens, times)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grounded", action="store_true")
    args = parser.parse_args()
    replay(args.source, args.previous, args.output, args.grounded)
