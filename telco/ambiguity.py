import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from telco.integrity import collisions
from telco.meaning import VALUE, measures
from telco.spans import cells, parse
from telco.synthesis import DOCUMENT, Fact


def alternatives(f: Fact, text: str) -> set[str]:
    if f.kind == "quantity":
        left, right = f.stem.split("____")
        if left not in text:
            return set()
        expr = re.escape(left) + "(" + VALUE.pattern + ")" + re.escape(right)
        return {match[1] for match in re.finditer(expr, text)}
    if f.kind != "field":
        return collisions(f, text)
    query = re.fullmatch(r'(.+), (.+) "([^"]+)", column "([^"]+)"', f.stem)
    if not query or query[1] not in text:
        return set()
    values = set()
    for s in parse(text):
        if not s.header or s.caption.strip("*# ") != query[1]:
            continue
        labels = cells(s.header)
        row = cells(s.body)
        if labels[0] == query[2] and row[0] == query[3] and query[4] in labels:
            values.add(row[labels.index(query[4])])
    return values


def reject(f: Fact) -> bool:
    return f.kind == "quantity" and bool(re.search(r"\d[,.]____|____[,.]\d", f.stem))


def warnings(f: Fact, values: set[str]) -> list[str]:
    flags = []
    if reject(f):
        flags.append("decimal_fragment")
    if f.kind == "quantity":
        amounts = measures(f.value)
        if not amounts or not any(measures(v) == amounts for v in values):
            flags.append("missing")
        if any(measures(v) != amounts for v in values):
            flags.append("competing")
        if len(re.findall(r"\b\d+(?:\.\d+)?\b", f.stem)) >= 3:
            flags.append("multiple_numbers")
    else:
        if f.value not in values:
            flags.append("missing")
        if len(values) > 1:
            flags.append("competing")
    if re.search(
        r"\b(?:such|previous|above|below|aforementioned|these|this|it|otherwise)\b",
        f.stem,
        re.IGNORECASE,
    ):
        flags.append("context")
    if f.kind == "definition" and re.match(
        r"(?:known |input |output |information |reference |attribute )", f.value, re.IGNORECASE
    ):
        flags.append("heading")
    return flags


def examine(db: Path, folder: Path, out: Path) -> None:
    facts: dict[str, Fact] = {}
    specs: dict[str, list[str]] = defaultdict(list)
    values: dict[str, set[str]] = defaultdict(set)
    for line in (folder / "provenance.jsonl").read_text().splitlines():
        raw = json.loads(line)
        key = raw.pop("ID")
        facts[key] = Fact(**raw)
        specs[facts[key].spec].append(key)
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for doc, body in conn.execute("SELECT doc_id,text FROM bm25_index"):
            m = DOCUMENT.fullmatch(doc)
            if not m:
                continue
            for key in specs.get(m[1] + "." + m[2] + (m[3] or ""), []):
                values[key].update(alternatives(facts[key], body))
    notes = {key: warnings(f, values[key]) for key, f in facts.items()}
    flags = {key: problems for key, problems in notes.items() if problems}
    counts = Counter(p for issues in flags.values() for p in issues)
    with out.open("x") as stream:
        print(
            json.dumps(
                {"count": len(facts), "flagged": len(flags), "warnings": counts, "ids": flags},
                indent=2,
            ),
            file=stream,
        )
    print(len(facts), len(flags), counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if args.strict and any(
        reject(Fact(**{k: v for k, v in json.loads(s).items() if k != "ID"}))
        for s in (args.data / "provenance.jsonl").read_text().splitlines()
    ):
        raise ValueError("Malformed decimal in benchmark. Rebuild before evaluation.")
    examine(next(Path("../data/db").glob("*fts.db")), args.data, args.out)
