import json
import re
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from open_telco_rag.types import SearchResult

from telco.anchor29 import action
from telco.audit15 import rows
from telco.bank22 import verify, wording
from telco.contrast29 import paired
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.language17 import suffix
from telco.synthesis import Fact, Item, export
from telco.trial21 import ROOT, Search

KEYS = ("subject", "swapped")
BASE = ROOT / "p30actors"
DEST = re.compile(r"\bto the ([A-Z][A-Z0-9-]{1,14})\b")


def candidates(pool: list[Fact], dev: set[str], blocked: set[str], n: int) -> list[Fact]:
    allowed = [f for f in pool if f.family in dev and f.kind == "sequence" and f.doc not in blocked]
    Random(300317).shuffle(allowed)
    allowed.sort(key=lambda f: (not bool(DEST.search(f.evidence)), "-" not in f.value))
    keep = []
    used = set()
    stems = set()
    per: Counter[str] = Counter()
    for f in allowed:
        if f.doc in used or f.key in stems or per[f.family] >= 10:
            continue
        test = action(wording(f, f.value, 0), (f.evidence,))
        if test is None or test.expected != f.value or test.claimed != f.value:
            continue
        used.add(f.doc)
        stems.add(f.key)
        per[f.family] += 1
        keep.append(f)
        if len(keep) == n:
            return keep
    raise ValueError("Insufficient independent procedures")


def claim(f: Fact, other: str) -> tuple[Item, Item]:
    if other == f.value or f.kind != "sequence":
        raise ValueError("Invalid replacement actor")

    def make(v: str, label: str) -> Item:
        return Item(f, wording(f, v, 0) + suffix(f), {}, label)

    a, b = make(f.value, "TRUE"), make(other, "FALSE")
    paired([a], [b])
    return a, b


def build() -> None:
    dev = [x.fact for x in rows(ROOT / "p22bank/dev")]
    pool = [Fact(**json.loads(s)) for s in (ROOT / "p22pool.jsonl").read_text().splitlines()]
    result = candidates(pool, {f.family for f in dev}, {f.doc for f in dev}, 50)
    actors = sorted({f.value for f in result})
    pairs = []
    for f in result:
        recipients = DEST.findall(f.evidence)
        other = next(a for a in recipients + actors if a != f.value)
        pairs.append(claim(f, other))
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        folder = Path(tmp) / "actors"
        folder.mkdir()
        for i, k in enumerate(KEYS):
            batch = [pair[i] for pair in pairs]
            verify(batch)
            if len({x.question for x in batch}) != 50:
                raise ValueError("Repeated claim")
            export(folder / k, batch)
        folder.rename(BASE)
    print(
        len(result),
        len({f.family for f in result}),
        sum(bool(DEST.search(f.evidence)) for f in result),
    )


def source(key: str) -> Dataset:
    if key not in KEYS:
        raise ValueError("Unknown panel")
    return Dataset.load(BASE / key)


def frozen(key: str) -> Search:
    items = rows(BASE / key)
    passages = Documents(DATABASE).read([item.fact.doc for item in items])
    cache = {}
    for q, item, text in zip(source(key).questions, items, passages, strict=True):
        if not text or q.question != item.question or q.question in cache:
            raise ValueError("Invalid evidence")
        cache[q.question] = [SearchResult(text, 0, {}, item.fact.doc)]
    return cache.__getitem__


if __name__ == "__main__":
    build()
    for k in KEYS:
        frozen(k)
