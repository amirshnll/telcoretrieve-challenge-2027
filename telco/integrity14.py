import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean

from telco.bank12 import exclusions, separate
from telco.bank14 import forms
from telco.contrast_audit import extract
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.integrity13 import decode
from telco.language14 import parse
from telco.meaning import measures
from telco.synthesis import DOCUMENT, Fact, Item


def similarity(a: str, b: str) -> float:
    x, y = (set(re.findall(r"\w+", s.casefold())) for s in (a, b))
    return len(x & y) / max(1, len(x | y))


def verify_pair(a: Item, b: Item) -> None:
    if (
        a.fact != b.fact
        or a.options != b.options
        or a.answer != b.answer
        or parse(a.question).stem == parse(b.question).stem
    ):
        raise ValueError("Invalid pair")


def reading(value: str, f: Fact) -> bool:
    if f.kind == "quantity" and measures(f.value):
        return measures(value) == measures(f.value)
    return value.casefold() == f.value.casefold()


def inspect_label(item: Item) -> None:
    f = item.fact
    if item.options:
        if [k for k, v in item.options.items() if reading(v, f)] != [item.answer] or len(
            item.options
        ) not in (3, 4, 5):
            raise ValueError("Invalid options")
        return
    query = item.question.split(" (according to 3GPP Rel-19,")[0]
    proposed = set()
    for i in range(3):
        prefix, tail = forms(f, "<value>", False, i)[0].split("<value>")
        if query.startswith(prefix) and query.endswith(tail):
            proposed.add(query[len(prefix) : len(query) - len(tail)])
    if len(proposed) != 1 or item.answer != ("TRUE" if reading(proposed.pop(), f) else "FALSE"):
        raise ValueError("Mismatched assertion")


def items(folder: Path) -> list[Item]:
    data = Dataset.load(folder)
    rows = []
    for q, line in zip(
        data.questions, (folder / "provenance.jsonl").read_text().splitlines(), strict=True
    ):
        raw = json.loads(line)
        if q.id != raw.pop("ID"):
            raise ValueError("Order")
        row = Item(Fact(**raw), q.question, q.options, data.labels[q.id])
        inspect_label(row)
        rows.append(row)
    return rows


def audit_bank(root: Path) -> dict[str, object]:
    dev, old = exclusions(root)
    for folder in ("p12blind", "p13blind"):
        for line in (root / folder / "provenance.jsonl").read_text().splitlines():
            raw = json.loads(line)
            raw.pop("ID")
            old.add(Fact(**raw))
    for group in json.loads((root / "p13blind/pairs.json").read_text()):
        old.update(x.fact for x in decode(group))
    train, test, rewrite = (items(root / part) for part in ("p14dev", "p14blind", "p14rewrite"))
    if (len(train), len(test)) != (100, 200):
        raise ValueError("Sample size")
    for a, b in zip(test, rewrite, strict=True):
        verify_pair(a, b)
    if {r.fact.family for r in train} - dev:
        raise ValueError("Development family")
    separate([r.fact for r in train], set(), old)
    separate([r.fact for r in test], dev, old | {r.fact for r in train})
    facts = [r.fact for r in train + test]
    by_spec: dict[str, list[int]] = defaultdict(list)
    for i, (f, body) in enumerate(
        zip(facts, Documents(DATABASE).read([f.doc for f in facts]), strict=True)
    ):
        if not body or f.evidence not in body:
            raise ValueError("Missing support")
        by_spec[f.spec].append(i)
    db = next(Path("../data/db").glob("*fts.db"))
    values: dict[int, set[str]] = defaultdict(set)
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for doc, body in conn.execute("select doc_id,text from bm25_index"):
            m = DOCUMENT.fullmatch(doc)
            if not m:
                continue
            for i in by_spec.get(m[1] + "." + m[2] + (m[3] or ""), []):
                values[i].update(extract(facts[i], body))
    flagged = [i for i, f in enumerate(facts) if values[i] != {f.value}]
    official = Dataset.load(root.parent / "data/Test.csv")
    if official.labels:
        raise ValueError("Test labels")
    stems = {parse(q.question).stem for q in official.questions}
    new = {parse(r.question).stem for r in train + test + rewrite}
    if stems & new:
        raise ValueError("Official overlap")
    near = [max(similarity(parse(r.question).stem, s) for s in stems) for r in test]
    return {
        "facts": len(facts),
        "labels": len(train + test + rewrite),
        "old_facts": len(old),
        "family_overlap": len({x.fact.family for x in test} & dev),
        "unique_test_families": len({x.fact.family for x in test}),
        "ambiguous_indices": flagged,
        "official_exact_overlap": len(stems & new),
        "max_token_jaccard_official": max(near),
        "mean_token_jaccard_official": mean(near),
        "mean_rewrite_jaccard": mean(
            similarity(parse(a.question).stem, parse(b.question).stem)
            for a, b in zip(test, rewrite, strict=True)
        ),
        "choice_counts": Counter(str(len(r.options)) for r in test),
    }


if __name__ == "__main__":
    root = Path("../runs")
    info = audit_bank(root)
    print(info)
    (root / "p14quality.json").write_text(json.dumps(info, indent=2) + "\n")
    if info["ambiguous_indices"]:
        raise ValueError("Conflicting sources")
