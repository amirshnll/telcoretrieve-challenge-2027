import argparse
import csv
import json
import sqlite3
from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from typing import TypedDict

from open_telco_rag.challenge.questions import load_questions

from telco.audit import audit
from telco.bank import validate
from telco.diagnose import Dataset, diagnose
from telco.runner import Report, metrics
from telco.synthesis import Fact, Item, Registry


class Trace(TypedDict):
    id: str
    evidence: list[str]


def isolate(left: set[str], right: set[str]) -> None:
    families = {value.split("-")[0] for value in left}
    if any(value.split("-")[0] in families for value in right):
        raise ValueError("Shared specification family")


def answers(path: Path) -> dict[str, str]:
    with path.open(newline="") as file:
        return {r["ID"]: r["answer"] for r in csv.DictReader(file)}


def verify(bank: Path, db: Path) -> None:
    registry = Registry()
    manifest = json.loads((bank / "manifest.json").read_text())
    specs: list[set[str]] = []
    evidence: dict[str, str] = {}
    for name, size in (("dev", 300), ("holdout", 200)):
        folder = bank / name
        for filename, digest in manifest[name]["sha256"].items():
            if sha256((folder / filename).read_bytes()).hexdigest() != digest:
                raise ValueError("Checksum mismatch")
        items: list[Item] = []
        labels = answers(folder / "answers.csv")
        records = (folder / "provenance.jsonl").read_text().splitlines()
        for q, line in zip(load_questions(folder / "questions.csv"), records, strict=True):
            record = json.loads(line)
            if record.pop("ID") != q.id:
                raise ValueError("Misaligned source")
            f = Fact(**record)
            if not registry.accept(f):
                raise ValueError("Duplicate evidence")
            evidence[f.doc] = f.evidence
            items.append(Item(f, q.question, q.options, labels[q.id]))
        validate(items, name, size)
        specs.append({item.fact.spec for item in items})
    isolate(*specs)
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for doc, body in conn.execute("SELECT doc_id,text FROM bm25_index"):
            if doc in evidence and evidence[doc] in body:
                del evidence[doc]
    if evidence:
        raise ValueError("Missing or fabricated evidence")
    print("Verified 500 sources and labels. No shared families or duplicate questions.")


def compare(data: Path, out: Path, trace: list[Trace]) -> dict[str, float]:
    labels = answers(data / "answers.csv")
    predicted = answers(out)
    counts: Counter[str] = Counter()
    records = (data / "provenance.jsonl").read_text().splitlines()
    for rec, line in zip(trace, records, strict=True):
        row = json.loads(line)
        key = rec["id"]
        if row["ID"] != key:
            raise ValueError(key)
        hits = rec["evidence"]
        counts["top"] += int(row["doc"] == hits[0])
        counts["five"] += int(row["doc"] in hits[:5])
        group = "tf" if labels[key] in ("TRUE", "FALSE") else "mc"
        for kind in (row["kind"], group):
            counts[f"{kind}_count"] += 1
            counts[f"{kind}_correct"] += int(predicted[key] == labels[key])
    return {
        "hit_at_1": counts["top"] / len(trace),
        "hit_at_5": counts["five"] / len(trace),
        **dict(counts),
    }


def review(data: Path, folder: Path) -> Report:
    predictions = folder / "submission.csv"
    trace: list[Trace] = [
        json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()
    ]
    source = data / "questions.csv"
    checked = audit(source, folder)
    report = metrics(source, predictions, data / "answers.csv")
    report.update(checked)
    report.update(compare(data, predictions, trace))
    diagnose(Dataset.load(data), folder, folder / "diagnostics")
    (folder / "score.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path, nargs="?")
    args = parser.parse_args()
    if args.run:
        print(review(args.data, args.run))
    else:
        verify(args.data, next(Path("../data/db").glob("*fts.db")))
