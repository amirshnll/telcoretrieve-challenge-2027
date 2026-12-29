import argparse
import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean

from telco.ambiguity import alternatives, warnings
from telco.challenging import verify
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.fresh import prior
from telco.synthesis import Fact, Item


def overlap(a: str, b: str) -> float:
    return SequenceMatcher(None, a.casefold(), b.casefold(), autojunk=False).ratio()


def extract(f: Fact, text: str) -> set[str]:
    if f.kind == "quantity" and "____/" in f.stem:
        left, right = f.stem.split("____")
        return set(
            re.findall(re.escape(left) + r"(\d+(?:\.\d+)?\s*[A-Za-z]+)" + re.escape(right), text)
        )
    if f.kind != "definition":
        return alternatives(f, text)
    if f.stem not in text:
        return set()
    return set(
        re.findall(r"^\*\*([^*\n]+):\*\* " + re.escape(f.stem) + r"\.*[ \t]*$", text, re.MULTILINE)
    )


def unique(a: set[str], b: set[str]) -> None:
    if a & b:
        raise ValueError("Shared reference")


def audit(root: Path) -> dict[str, object]:
    used, dev, old = prior(root)
    for name in ("practice", "natural"):
        for json_line in (root / "p9set" / name / "provenance.jsonl").read_text().splitlines():
            raw = json.loads(json_line)
            raw.pop("ID")
            f = Fact(**raw)
            used.add(f.family)
            old.add(f)
    seen = {x.doc for x in old}
    keys = {x.key for x in old}
    docs = Documents(DATABASE)
    facts: dict[str, Fact] = {}
    specs: dict[str, list[str]] = defaultdict(list)
    result: dict[str, object] = {}
    for name, n in (("practice", 80), ("blind", 120), ("reserve", 80)):
        folder = root / "p10set" / name
        data = Dataset.load(folder)
        rows = [json.loads(line) for line in (folder / "provenance.jsonl").read_text().splitlines()]
        bodies = docs.read([r["doc"] for r in rows])
        families = set()
        ratios: list[float] = []
        if len(rows) != n:
            raise ValueError("Incomplete set")
        for q, row, text in zip(data.questions, rows, bodies, strict=True):
            if row.pop("ID") != q.id:
                raise ValueError("Wrong order")
            f = Fact(**row)
            verify(Item(f, q.question, q.options, data.labels[q.id]))
            if not text or f.evidence not in text or f.doc in seen or f.key in keys:
                raise ValueError(f"Unverified or reused {q.id}")
            seen.add(f.doc)
            keys.add(f.key)
            families.add(f.family)
            specs[f.spec].append(q.id)
            facts[q.id] = f
            if q.options:
                ratios.extend(overlap(v, f.value) for v in q.options.values() if v != f.value)
        if name != "practice":
            unique(families, dev)
        if name == "blind":
            unique(families, used)
        dev.update(families)
        result[name] = {"n": n, "families": len(families), "option_similarity": mean(ratios)}
    db = next(Path("../data/db").glob("*fts.db"))
    values: dict[str, set[str]] = defaultdict(set)
    titles = {}
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for doc, text in conn.execute("select doc_id,text from bm25_index order by rowid"):
            fn = doc.split("::")[0]
            if doc.endswith("::0"):
                m = re.search(r"3GPP (?:TS|TR) (\d{2}\.\d{3}(?:-\d+)?)\b", text[:120])
                if m:
                    titles[fn] = m[1]
            for k in specs.get(titles.get(fn, ""), []):
                values[k].update(extract(facts[k], text))
    flags = {k: v for k, f in facts.items() if (v := warnings(f, values[k]))}
    result["flags"] = flags
    result["invalid"] = [
        k for k, v in flags.items() if set(v) & {"missing", "competing", "decimal_fragment"}
    ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summary = audit(args.root)
    print(summary)
    with args.out.open("x") as stream:
        print(json.dumps(summary, indent=2), file=stream)
    if summary["invalid"]:
        raise ValueError("Ambiguous references")
