import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from random import Random

from telco.diagnose import Dataset
from telco.synthesis import DOCUMENT, NUMBER, Fact, compose


def pattern(f: Fact) -> re.Pattern[str]:
    if f.kind == "quantity":
        before, after = f.stem.split("____")
        return re.compile(
            re.escape(before) + "(" + NUMBER.pattern + ")" + re.escape(after.rstrip("."))
        )
    if f.kind == "definition":
        return re.compile(r"\*\*([^*\n]+):\*\* " + re.escape(f.stem) + r"\.")
    if f.kind == "actor":
        return re.compile(r"The ([A-Z0-9-]+) shall " + re.escape(f.stem) + r"\.")
    field, desc = f.stem.split(' ("', 1)
    return re.compile(
        r"\|\s*"
        + re.escape(field)
        + r"\s*\|\s*([^|\n]+?)\s*\|[^|\n]*\|[^|\n]*\|\s*"
        + re.escape(desc[:-2])
        + r"[ \t]*(?:\||\n|$)"
    )


def collisions(f: Fact, text: str) -> set[str]:
    return set(pattern(f).findall(text))


def flags(f: Fact, values: set[str]) -> list[str]:
    notes = []
    if f.kind == "field" and not f.evidence.endswith("|"):
        notes.append("partial_row")
    if len(values) > 1:
        notes.append("competing_values")
    if f.value not in values:
        notes.append("unverified")
    if f.evidence.count("(") != f.evidence.count(")") or re.search(
        r"\b(?:i\.e|e\.g|etc|Rec)\.$", f.evidence
    ):
        notes.append("fragment")
    if f.kind == "definition" and re.fullmatch(
        r"Known Consumers|Observation \d+|Reference Points", f.value, re.IGNORECASE
    ):
        notes.append("heading")
    if re.search(
        r"\b(?:above|below|these|this procedure|that procedure|said|aforementioned|such a|the"
        r" following)\b",
        f.stem,
        re.IGNORECASE,
    ):
        notes.append("context")
    return notes


def valid_statement(f: Fact, q: str, label: str) -> bool:
    if label == "TRUE":
        return q == compose(f, "TRUE", [], Random(0)).question
    if label != "FALSE":
        return False
    skeleton = compose(f, "FALSE", ["<value>"], Random(0)).question
    left, right = skeleton.split("<value>")
    if not q.startswith(left) or not q.endswith(right):
        return False
    value = q[len(left):-len(right)].strip()
    return (
        bool(value)
        and value.casefold() != f.value.casefold()
        and value.casefold() not in f.evidence.casefold()
    )


def check(folder: Path, db: Path, out: Path) -> None:
    data = Dataset.load(folder)
    facts: dict[str, Fact] = {}
    by_spec: dict[str, list[str]] = defaultdict(list)
    values: dict[str, set[str]] = defaultdict(set)
    sources = set()
    for line in (folder / "provenance.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = row.pop("ID")
        f = Fact(**row)
        facts[key] = f
        by_spec[f.spec].append(key)
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for doc, body in conn.execute("SELECT doc_id,text FROM bm25_index"):
            m = DOCUMENT.fullmatch(doc)
            if not m:
                continue
            spec = m[1] + "." + m[2] + (m[3] or "")
            for key in by_spec.get(spec, []):
                f = facts[key]
                if f.doc == doc and f.evidence in body:
                    sources.add(key)
                values[key].update(collisions(f, body))
    issues: dict[str, dict[str, list[str]]] = {}
    counts: Counter[str] = Counter()
    for q in data.questions:
        f = facts[q.id]
        label = data.labels[q.id]
        possible = values[q.id]
        notes = flags(f, possible)
        if q.id not in sources:
            notes.append("source_mismatch")
        if q.options:
            if q.options[label] != f.value or len(set(q.options.values())) != 4:
                notes.append("key_mismatch")
            if len(possible.intersection(q.options.values())) > 1:
                notes.append("competing_options")
        elif not valid_statement(f, q.question, label):
            notes.append("statement_mismatch")
        if notes:
            issues[q.id] = {"flags": notes, "values": sorted(possible)}
            counts.update(notes)
    report = {
        "count": len(facts),
        "sources": len(sources),
        "flagged": len(issues),
        "counts": dict(counts),
        "issues": issues,
    }
    with out.open("x") as file:
        print(json.dumps(report, indent=2), file=file)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    check(args.data, next(Path("../data/db").glob("*fts.db")), args.out)
