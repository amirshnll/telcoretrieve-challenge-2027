import json
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from telco.audit15 import rows
from telco.audit16 import check_stems
from telco.audit17 import band, check_balance, extras, sources
from telco.bank12 import separate
from telco.bank16 import unambiguous
from telco.bank17 import earlier, verify_source
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.fields18 import Expanded, ExpandedBank, verify_row
from telco.language17 import verify
from telco.synthesis import DOCUMENT, Fact

TOPICS = ("actor", "dual", "quantity", "reference", "field")


def stratify(counts: Counter[str], families: list[str]) -> Counter[str]:
    return Counter(band(counts[f]) for f in families)


def validate_mix(kinds: list[str], sizes: list[int]) -> None:
    if Counter(kinds) != {k: 40 for k in TOPICS}:
        raise ValueError("Invalid tasks")
    for k in TOPICS:
        if Counter(n for t, n in zip(kinds, sizes, strict=True) if t == k) != {
            0: 20,
            3: 4,
            4: 10,
            5: 6,
        }:
            raise ValueError("Invalid format balance")


def validate_evidence(
    facts: list[Fact], texts: Sequence[str | None], values: list[set[str]]
) -> None:
    for f, t, v in zip(facts, texts, values, strict=True):
        if not t or f.evidence not in t or v != {f.value}:
            raise ValueError("Unverified fact")


def verify_corpus(facts: list[Fact]) -> None:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(facts):
        groups[f.spec].append(i)
    db = next(Path("../data/db").glob("*fts.db"))
    values: list[set[str]] = [set() for f in facts]
    tables: dict[int, list[str]] = defaultdict(list)
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for doc, body in conn.execute("select doc_id,text from bm25_index"):
            m = DOCUMENT.fullmatch(doc)
            if not m:
                continue
            for i in groups.get(m[1] + "." + m[2] + (m[3] or ""), []):
                if facts[i].kind == "field":
                    tables[i].append(body)
                fn = verify_row if facts[i].kind == "field" else sources
                values[i].update(fn(facts[i], body))
    validate_evidence(facts, Documents(DATABASE).read([f.doc for f in facts]), values)
    if len(tables) != 40 or any(not unambiguous(facts[i], v) for i, v in tables.items()):
        raise ValueError("Table ambiguity")


def history(root: Path) -> tuple[set[str], set[Fact]]:
    dev, old = earlier(root)
    last = root / "p17blind"
    old.update(i.fact for i in rows(last))
    old.update(x for x in extras(last) if x)
    return dev, old


def inspect(root: Path, left: Path, right: Path) -> dict[str, object]:
    dev, old = history(root)
    counts = Counter(f.family for f in old)
    a, b = rows(left), rows(right)
    extra = extras(left)
    for k in ("extras", "strata", "prior"):
        if (left / (k + ".json")).read_bytes() != (right / (k + ".json")).read_bytes():
            raise ValueError("Misaligned variant")
    prior = json.loads((left / "prior.json").read_text())
    kinds = json.loads((left / "strata.json").read_text())
    for x, y, z, k, n in zip(a, b, extra, kinds, prior, strict=True):
        if k != ("dual" if z else x.fact.kind) or n != counts[x.fact.family]:
            raise ValueError("Wrong provenance")
        if k == "reference":
            verify_source(x, y)
        else:
            verify(x, y, z)
    facts = [x.fact for x in a] + [f for f in extra if f]
    if len(facts) != 240:
        raise ValueError("Missing sources")
    separate(facts, dev, old)
    for batch in (a, b):
        validate_mix(kinds, [len(x.options) for x in batch])
        check_balance([len(x.options) for x in batch], [x.answer for x in batch if not x.options])
    blocked = [
        q.question
        for path in (root / "p17blind", root / "p17rewrite", root.parent / "data/Test.csv")
        for q in Dataset.load(path).questions
    ]
    check_stems([x.question for x in a], [x.question for x in b], blocked)
    verify_corpus(facts)
    return {
        "seed": 180427,
        "prior": len(old),
        "sources": len(facts),
        "families": len({f.family for f in facts}),
        "usage": stratify(counts, [x.fact.family for x in a]),
        "tasks": Counter(kinds),
    }


def build(root: Path) -> None:
    dev, old = history(root)
    db = Expanded(old, dev)
    db.scan()
    bank = ExpandedBank(db)
    bank.rng = Random(180427)
    print("Inventory complete", len(old))
    bank.fresh()
    for i, k in enumerate(("quantity", "field", "actor")):
        bank.singles(k, i)
        print(k, len(bank.cases))
    bank.doubles()
    with TemporaryDirectory(dir=root.parent) as tmp:
        bank.save(Path(tmp))
        a, b = Path(tmp) / "p17blind", Path(tmp) / "p17rewrite"
        info = inspect(root, a, b)
        print(info)
        for folder, name in ((a, "p18blind"), (b, "p18rewrite")):
            folder.rename(root / name)
        (root / "p18quality.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    build(Path("../runs"))
