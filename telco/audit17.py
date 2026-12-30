import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from telco.audit15 import rows
from telco.audit16 import check_stems
from telco.bank12 import separate
from telco.bank16 import unambiguous
from telco.bank17 import citations, earlier, verify_source
from telco.contrast_audit import extract
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.language14 import intent, parse, profile
from telco.language17 import verify
from telco.synthesis import DOCUMENT, Fact


def distance(a: dict[str, int], b: dict[str, int]) -> float:
    x, y = sum(a.values()), sum(b.values())
    if not x or not y or min(*a.values(), *b.values()) < 0:
        raise ValueError("Invalid frequencies")
    return 0.5 * sum(abs(a.get(k, 0) / x - b.get(k, 0) / y) for k in sorted(a.keys() | b.keys()))


def check_balance(sizes: list[int], labels: list[str]) -> None:
    if Counter(sizes) != {0: 100, 3: 20, 4: 50, 5: 30} or Counter(labels) != {
        "TRUE": 50,
        "FALSE": 50,
    }:
        raise ValueError("Wrong task mix")


def band(n: int) -> str:
    if n < 0:
        raise ValueError("Negative frequency")
    return "new" if not n else "rare" if n <= 2 else "frequent"


def sources(f: Fact, text: str) -> set[str]:
    if f.kind != "reference":
        return extract(f, text)
    return {x.value for x in citations(f.doc, f.spec, f.standard, text) if x.key == f.key}


def extras(bank: Path) -> list[Fact | None]:
    return [Fact(**x) if x else None for x in json.loads((bank / "extras.json").read_text())]


def topics(data: Dataset) -> Counter[str]:
    return Counter(intent(parse(q.question).stem, q.options) for q in data.questions)


def audit_bank(root: Path) -> dict[str, object]:
    dev, old = earlier(root)
    counts = Counter(x.family for x in old)
    left, right = root / "p17blind", root / "p17rewrite"
    a, b = rows(left), rows(right)
    extra = extras(left)
    for k in ("extras", "strata", "prior"):
        if (left / (k + ".json")).read_bytes() != (right / (k + ".json")).read_bytes():
            raise ValueError("Misaligned variant")
    prior = json.loads((left / "prior.json").read_text())
    strata = json.loads((left / "strata.json").read_text())
    if Counter(strata) != {k: 40 for k in ("quantity", "actor", "reference", "dual", "field")}:
        raise ValueError("Missing stratum")
    for x, y, z, k, n in zip(a, b, extra, strata, prior, strict=True):
        if k != ("dual" if z else x.fact.kind) or n != counts[x.fact.family]:
            raise ValueError("Wrong provenance")
        if k == "reference":
            if n:
                raise ValueError("Family seen previously")
            verify_source(x, y)
        else:
            verify(x, y, z)
    facts = [x.fact for x in a] + [z for z in extra if z]
    separate(facts, dev, old)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, (f, text) in enumerate(
        zip(facts, Documents(DATABASE).read([f.doc for f in facts]), strict=True)
    ):
        if not text or f.evidence not in text:
            raise ValueError("Source mismatch")
        groups[f.spec].append(i)
    db = next(Path("../data/db").glob("*fts.db"))
    values: dict[int, set[str]] = defaultdict(set)
    tables: dict[int, list[str]] = defaultdict(list)
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for doc, body in conn.execute("select doc_id,text from bm25_index"):
            m = DOCUMENT.fullmatch(doc)
            if not m:
                continue
            for i in groups.get(m[1] + "." + m[2] + (m[3] or ""), []):
                if facts[i].kind == "field":
                    tables[i].append(body)
                values[i].update(sources(facts[i], body))
    if any(values[i] != {f.value} for i, f in enumerate(facts)):
        raise ValueError("Conflict")
    if len(tables) != 40 or any(not unambiguous(facts[i], t) for i, t in tables.items()):
        raise ValueError("Table ambiguity")
    official = Dataset.load(root.parent / "data/Test.csv")
    if official.labels:
        raise ValueError("Unexpected labels")
    check_stems(
        [x.question for x in a], [x.question for x in b], [q.question for q in official.questions]
    )
    for batch in (a, b):
        check_balance([len(x.options) for x in batch], [x.answer for x in batch if not x.options])
    samples = {
        "official": official,
        "p16": Dataset.load(root / "p16blind"),
        "primary": Dataset.load(left),
        "paired": Dataset.load(right),
    }
    return {
        "sources": len(facts),
        "families": len({f.family for f in facts}),
        "previous": len(old),
        "dev_overlap": 0,
        "ambiguous": 0,
        "usage": Counter(map(band, prior)),
        "profiles": {k: profile(data.questions) for k, data in samples.items()},
        "intent_tv": {k: distance(topics(official), topics(data)) for k, data in samples.items()},
    }


if __name__ == "__main__":
    root = Path("../runs")
    info = audit_bank(root)
    (root / "p17quality.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info["intent_tv"])
