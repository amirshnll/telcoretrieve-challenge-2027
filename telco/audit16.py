import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from telco.audit15 import rows
from telco.bank12 import separate
from telco.bank16 import history, unambiguous, verify
from telco.contrast_audit import extract
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.language14 import parse
from telco.synthesis import DOCUMENT
from telco.validation import Result


def check_stems(first: list[str], second: list[str], official: list[str]) -> int:
    def clean(s: str) -> str:
        return " ".join(parse(s).stem.casefold().split())

    stems = {clean(x) for x in first + second}
    if (
        not first
        or len(first) != len(second)
        or len(stems) != 2 * len(first)
        or stems & {clean(x) for x in official}
    ):
        raise ValueError("Repeated stem")
    return len(stems)


def stability(first: list[Result], second: list[Result]) -> dict[str, int]:
    if not first:
        raise ValueError("Empty")
    c: Counter[str] = Counter()
    for x, y in zip(first, second, strict=True):
        if (x.key, x.topic, x.family, x.kind, x.truth) != (
            y.key,
            y.topic,
            y.family,
            y.kind,
            y.truth,
        ):
            raise ValueError("Different tasks")
        c["changed"] += int(x.answer != y.answer)
        c["both_correct"] += int(x.correct and y.correct)
        c[x.kind + "_both"] += int(x.correct and y.correct)
        c["both_wrong"] += int(not x.correct and not y.correct)
        c["lost"] += int(x.correct and not y.correct)
        c["gained"] += int(not x.correct and y.correct)
    return dict(c)


def audit_bank(root: Path) -> dict[str, object]:
    dev, old = history(root)
    a, b = rows(root / "p16blind"), rows(root / "p16rewrite")
    if len(a) != 200:
        raise ValueError("Incomplete panel")
    facts = [x.fact for x in a]
    separate(facts, dev, old)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, (x, y, text) in enumerate(
        zip(a, b, Documents(DATABASE).read([f.doc for f in facts]), strict=True)
    ):
        verify(x, y)
        if not text or x.fact.evidence not in text:
            raise ValueError("Source mismatch")
        groups[x.fact.spec].append(i)
    db = next(Path("../data/db").glob("*fts.db"))
    tables: dict[int, list[str]] = defaultdict(list)
    values: dict[int, set[str]] = defaultdict(set)
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for doc, body in conn.execute("select doc_id,text from bm25_index"):
            m = DOCUMENT.fullmatch(doc)
            if not m:
                continue
            for i in groups.get(m[1] + "." + m[2] + (m[3] or ""), []):
                if facts[i].kind == "field":
                    tables[i].append(body)
                values[i].update(extract(facts[i], body))
    if any(values[i] != {f.value} for i, f in enumerate(facts)):
        raise ValueError("Ambiguous values")
    if len(tables) != 40 or any(not unambiguous(facts[i], texts) for i, texts in tables.items()):
        raise ValueError("Numberless conflict")
    official = Dataset.load(root.parent / "data/Test.csv")
    if official.labels or {parse(q.question).stem for q in official.questions} & {
        parse(x.question).stem for x in a + b
    }:
        raise ValueError("Unexpected overlap")
    check_stems(
        [x.question for x in a], [x.question for x in b], [q.question for q in official.questions]
    )
    counts = Counter(str(len(q.options)) for q in official.questions)
    for batch in (a, b):
        if Counter(str(len(x.options)) for x in batch) != {k: 2 * v for k, v in counts.items()}:
            raise ValueError("Distribution drift")
        binary = Counter(x.answer for x in batch if not x.options)
        if binary != {"TRUE": 50, "FALSE": 50}:
            raise ValueError("Binary imbalance")
    return {
        "facts": len(facts),
        "variants": len(a + b),
        "families": len({f.family for f in facts}),
        "previous": len(old),
        "dev_overlap": 0,
        "official_stem_overlap": 0,
        "ambiguous": 0,
        "binary_pairs": 100,
        "mc_pairs": 100,
        "table_keys": len(tables),
        "historical_family_overlap": len({f.family for f in facts} & {f.family for f in old}),
    }


if __name__ == "__main__":
    root = Path("../runs")
    info = audit_bank(root)
    print(info)
    (root / "p16quality.json").write_text(json.dumps(info, indent=2) + "\n")
