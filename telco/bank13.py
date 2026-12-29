import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from random import Random

from telco.audit11 import validate_pair
from telco.bank12 import exclusions, modal_item, separate, verify_modal
from telco.challenging import create, glossary, verify
from telco.contrast_audit import extract
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.fresh import Example, pool_text
from telco.junction import Source, alternatives, fields, pair
from telco.meaning import Measure, measures
from telco.modality import parse_rule
from telco.synthesis import DOCUMENT, Fact, Item, export

TARGET = {
    "ms": "s",
    "seconds": "ms",
    "s": "ms",
    "minutes": "s",
    "hours": "min",
    "MHz": "kHz",
    "kHz": "Hz",
    "Hz": "kHz",
    "km": "m",
    "bits": "bytes",
    "bytes": "bits",
    "octets": "bits",
}


def schedule() -> list[tuple[str, str, int]]:
    return [
        (kind, label, i)
        for kind in ("single", "double", "choice", "force")
        for i, label in enumerate(list("ABCD") * 5 if kind == "choice" else ["TRUE", "FALSE"] * 10)
    ]


def check_conversion(row: Item) -> None:
    ref = measures(row.fact.value)
    if len(ref) != 1:
        raise ValueError("Invalid source units")
    if row.options:
        correct = [k for k, v in row.options.items() if measures(v) == ref]
        if len(set(row.options.values())) != 4 or correct != [row.answer]:
            raise ValueError("Ambiguous units")
    else:
        claimed = re.findall(r'equals "([^"]+)"', row.question)
        if (
            len(claimed) != 1
            or not measures(claimed[0])
            or row.answer != ("TRUE" if measures(claimed[0]) == ref else "FALSE")
        ):
            raise ValueError("Invalid conversion")


def converted(f: Fact, label: str, rng: Random) -> Item:
    n, unit = f.value.split()
    if unit not in TARGET or Decimal(n) <= 0:
        raise ValueError("No equivalent")
    target = TARGET[unit]
    value = Measure.parse(n, unit).render(target)
    others = [
        Measure.parse(str(Decimal(n) * r), unit).render(target)
        for r in (Decimal("0.1"), Decimal(2), Decimal(10))
    ]
    rng.shuffle(others)
    gap = f.stem.replace("____", "[value]")
    options = {}
    if label in tuple("ABCD"):
        others.insert("ABCD".index(label), value)
        options = dict(zip("ABCD", others, strict=True))
        question = f'Express the missing measurement in {target}: "{gap}".'
    else:
        claim = value if label == "TRUE" else others[0]
        question = f'The missing measurement in "{gap}" equals "{claim}" after unit conversion.'
    item = Item(f, question + f" (According to 3GPP {f.standard} {f.spec})", options, label)
    check_conversion(item)
    return item


def unique_pair(a: Source, b: Source) -> bool:
    x, y = a.fact, b.fact
    return (
        (x.spec, x.kind, x.standard) == (y.spec, y.kind, y.standard)
        and a.number != b.number
        and x.doc != y.doc
        and x.key != y.key
        and x.evidence.casefold() != y.evidence.casefold()
    )


@dataclass
class Inventory:
    old: set[Fact]
    dev: set[str]
    texts: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    pool: dict[str, list[Example]] = field(default_factory=lambda: defaultdict(list))
    rules: list[Fact] = field(default_factory=list)
    pairs: dict[tuple[str, str], list[Source]] = field(default_factory=lambda: defaultdict(list))
    known: dict[tuple[str, str], set[str]] = field(default_factory=lambda: defaultdict(set))

    def scan(self) -> None:
        titles = {}
        db = next(Path("../data/db").glob("*fts.db"))
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            for doc, text in conn.execute("select doc_id,text from bm25_index order by rowid"):
                fn = doc.split("::")[0]
                if doc.endswith("::0"):
                    m = re.search(r"3GPP (TS|TR) (\d{2}\.\d{3}(?:-\d+)?)\b", text[:120])
                    if m:
                        titles[fn] = (m[1], m[2])
                if fn not in titles:
                    continue
                standard, spec = titles[fn]
                match = DOCUMENT.fullmatch(doc)
                if (
                    spec.split("-")[0] in self.dev
                    or not match
                    or spec != match[1] + "." + match[2] + (match[3] or "")
                ):
                    continue
                self.texts[spec].append(text)
                for x in [
                    *pool_text(doc, text, standard, spec),
                    *glossary(doc, spec, standard, text),
                ]:
                    self.known[spec, x.fact.key].add(x.fact.value)
                    self.pool[x.fact.kind].append(x)
                for line in re.split(r"(?<=\.) |\n", text):
                    rule = parse_rule(line.strip())
                    if rule:
                        f = rule.fact(doc, spec, standard)
                        self.known[spec, f.key].add(f.value)
                        self.rules.append(f)
                for s in [
                    *alternatives(doc, spec, standard, text),
                    *fields(doc, spec, standard, text),
                ]:
                    self.pairs[s.fact.kind, spec].append(s)
                    self.known[spec, s.fact.key].add(s.fact.value)


class Sampler:
    def __init__(self, db: Inventory) -> None:
        self.db = db
        self.rng = Random(3112031)
        self.docs = {x.doc for x in db.old}
        self.keys = {x.key for x in db.old}
        self.seen = {x.evidence.casefold() for x in db.old}
        self.count: Counter[str] = Counter()
        self.rows: list[tuple[Item, str, tuple[Source, ...]]] = []

    def available(self, f: Fact) -> bool:
        return (
            f.doc not in self.docs
            and f.key not in self.keys
            and f.evidence.casefold() not in self.seen
            and len(self.db.known[f.spec, f.key]) == 1
        )

    def add(self, item: Item, k: str, sources: tuple[Source, ...] = ()) -> None:
        for fact in [s.fact for s in sources] or [item.fact]:
            if not self.available(fact):
                raise ValueError("Repeated fact")
            self.docs.add(fact.doc)
            self.keys.add(fact.key)
            self.seen.add(fact.evidence.casefold())
            self.count[fact.family] += 1
        self.rows.append((item, k, sources))

    def dual(self, kind: str) -> None:
        groups = [v for (k, _), v in self.db.pairs.items() if k == kind]
        self.rng.shuffle(groups)
        n = 0
        for limit in (2, 4, 8, 16):
            for pool in groups:
                if self.count[pool[0].fact.family] >= limit:
                    continue
                choices = [x for x in pool if self.available(x.fact)]
                self.rng.shuffle(choices)
                for a in choices:
                    b = next((x for x in choices if unique_pair(a, x)), None)
                    if b:
                        item = pair(a, b, n % 4)
                        validate_pair(item.question, item.answer, a, b)
                        self.add(item, "tables" if kind == "field" else "clauses", (a, b))
                        n += 1
                        if n == 20:
                            return
                        break
        raise ValueError(f"{kind} pairs {n}")

    def general(self, topic: str, n: int) -> None:
        pool = self.db.pool["quantity" if topic == "conversion" else topic]
        values = sorted({x.fact.value for x in pool})
        self.rng.shuffle(pool)
        labels = list("ABCD") * (n // 8) + ["TRUE", "FALSE"] * (n // 4)
        self.rng.shuffle(labels)
        for limit in (1, 2, 4, 8):
            for x in pool:
                f = x.fact
                if not self.available(f) or self.count[f.family] >= limit:
                    continue
                if topic == "conversion" and f.value.split()[-1] not in TARGET:
                    continue
                observed = set()
                for text in self.db.texts[f.spec]:
                    observed.update(extract(f, text))
                if observed != {f.value}:
                    continue
                try:
                    if topic == "conversion":
                        item = converted(f, labels[-1], self.rng)
                    else:
                        item = create(x, values, labels[-1], self.rng.randrange(4), self.rng)
                        verify(item)
                except ValueError:
                    continue
                self.add(item, topic)
                labels.pop()
                if not labels:
                    return
        raise ValueError(f"Shortfall {topic} {len(labels)}")

    def draw(self) -> None:
        for kind in ("field", "actor"):
            self.dual(kind)
            print("paired", kind, flush=True)
        for topic, n in (
            ("conversion", 24),
            ("quantity", 24),
            ("actor", 40),
            ("field", 56),
            ("definition", 56),
        ):
            self.general(topic, n)
            print(topic, n, flush=True)
        self.rng.shuffle(self.db.rules)
        order = schedule()
        self.rng.shuffle(order)
        for kind, label, i in order:
            choices = [f for f in self.db.rules if self.available(f)]
            f = min(choices, key=lambda f: self.count[f.family])
            item = modal_item(f, kind, label, i, self.rng)
            verify_modal(item, kind)
            self.add(item, kind)
        self.rng.shuffle(self.rows)


def build(out: Path) -> None:
    root = out.parent
    dev, old = exclusions(root)
    for line in (root / "p12blind/provenance.jsonl").read_text().splitlines():
        raw = json.loads(line)
        raw.pop("ID")
        old.add(Fact(**raw))
    db = Inventory(old, dev)
    db.scan()
    sampler = Sampler(db)
    sampler.draw()
    rows = sampler.rows
    facts = [item.fact for item, _, _ in rows] + [refs[1].fact for _, _, refs in rows if refs]
    separate(facts, dev, old)
    for f, body in zip(facts, Documents(DATABASE).read([f.doc for f in facts]), strict=True):
        if not body or f.evidence not in body:
            raise ValueError("Unknown evidence")
    questions = {item.question for item, _, _ in rows}
    previous = {
        q.question
        for path in (root / "p12blind", root.parent / "data/Test.csv")
        for q in Dataset.load(path).questions
    }
    if len(questions) != 320 or questions & previous:
        raise ValueError("Duplicate questions")
    summary = {
        "counts": Counter(k for _, k, _ in rows),
        "labels": Counter(item.answer for item, _, _ in rows),
        "evidence": len(facts),
        "families": len(sampler.count),
        "new_families": len(set(sampler.count) - {x.family for x in old}),
        "max_sources_per_family": max(sampler.count.values()),
        "prior_facts": len(old),
    }
    print(summary)
    export(out, [item for item, _, _ in rows])
    for name, payload in (
        ("manifest", summary),
        ("strata", [k for _, k, _ in rows]),
        ("pairs", [[asdict(x) for x in refs] for _, _, refs in rows]),
    ):
        (out / (name + ".json")).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    build(p.parse_args().out)
