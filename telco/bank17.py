import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random

from telco.audit15 import rows
from telco.bank12 import separate
from telco.bank13 import TARGET, Inventory, Sampler
from telco.bank15 import assertion, construct
from telco.bank16 import history, unambiguous
from telco.contrast_audit import extract
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.fresh import Example
from telco.integrity14 import inspect_label, verify_pair
from telco.language14 import parse, profile
from telco.language17 import dual, phrases, plan, suffix, verify
from telco.synthesis import DOCUMENT, Fact, Item, export

REF = re.compile(
    r"(?m)^(?:- )?" r'\[\w+\] 3GPP ((?:TS|TR) \d\d\.\d{3}(?:-\d+)?): "([^"\n]{16,130})"\.? *$'
)


def citations(doc: str, spec: str, standard: str, text: str) -> list[Fact]:
    return [
        Fact(doc, spec, "reference", m[2], m[1], m[0].strip(), standard)
        for m in REF.finditer(text)
        if m[1].split()[1] != spec
        and len(m[2].split()) >= 4
        and not re.search(r"\d\d\.\d{3}|@|____", m[2])
    ]


def source_forms(f: Fact, v: str) -> tuple[str, str]:
    if not v:
        return (
            f'Which specification is cited for "{f.stem}"?',
            f'What document identifier corresponds to the reference titled "{f.stem}"?',
        )
    return (
        f'The document cited for "{f.stem}" is {v}.',
        f'{v} is referenced under the title "{f.stem}".',
    )


def verify_source(a: Item, b: Item) -> None:
    verify_pair(a, b)
    f = a.fact
    v = ""
    if a.options:
        inspect_label(a)
        if len(set(a.options.values())) != len(a.options):
            raise ValueError("Repeated choice")
    else:
        v = b.question.partition(" is referenced")[0]
        if not re.fullmatch(r"(?:TS|TR) \d\d\.\d{3}(?:-\d+)?", v):
            raise ValueError("Bad citation")
        if a.answer != ("TRUE" if v == f.value else "FALSE"):
            raise ValueError("Wrong value")
    if (a.question, b.question) != tuple(t + suffix(f) for t in source_forms(f, v)):
        raise ValueError("Citation mismatch")


def source_pair(f: Fact, n: int, key: str, pool: list[str], rng: Random) -> tuple[Item, Item]:
    candidates = [v for v in pool if v != f.value and v.split()[1] != f.spec]
    rng.shuffle(candidates)
    candidates.sort(key=lambda v: v[:5] != f.value[:5])
    opts = {}
    val = ""
    if n:
        values = candidates[: n - 1]
        values.insert("ABCDE".index(key), f.value)
        opts = dict(zip("ABCDE"[:n], values, strict=True))
    else:
        val = f.value if key == "TRUE" else candidates[0]
    x, y = source_forms(f, val)
    a, b = Item(f, x + suffix(f), opts, key), Item(f, y + suffix(f), opts, key)
    verify_source(a, b)
    return a, b


def suitable(x: Example, n: int) -> bool:
    f = x.fact
    if "@" in f.stem or "@" in f.value or len(f.stem.split()) > 32:
        return False
    if f.kind == "quantity":
        return (
            "/" not in f.stem
            and "____-" not in f.stem
            and f.value.split()[-1] in TARGET
            and (not n or f.stem.rstrip(".").endswith("____"))
        )
    if f.kind == "field":
        keys = re.findall('"([^"]+)"', f.stem)
        return len(keys) == 2 and len(keys[0]) >= 4 and len(x.local) >= max(1, n - 1)
    if f.kind == "actor":
        return f.value not in {"IF", "AS", "IE", "AND"} and len(f.stem.split()) >= 4
    return len(f.stem.split()) >= 6 and not re.search(
        r"\b(?:shall|requirement|test case|test purpose|P?REQ-|note|example|step)\b",
        f.value + " " + f.stem,
        re.IGNORECASE,
    )


def prioritize(f: Fact, counts: dict[str, int]) -> int:
    return counts.get(f.family, 0)


def earlier(root: Path) -> tuple[set[str], set[Fact]]:
    dev, old = history(root)
    old.update(i.fact for i in rows(root / "p16blind"))
    return dev, old


@dataclass(frozen=True)
class Case:
    a: Item
    b: Item
    topic: str
    extra: Fact | None = None


class Bank:
    def __init__(self, db: Inventory) -> None:
        self.db = db
        self.used = Sampler(db)
        self.rng = Random(170427)
        self.counts = Counter(x.family for x in db.old)
        self.cases: list[Case] = []

    def unique(self, f: Fact) -> bool:
        return self.used.available(f) and {
            v for t in self.db.texts[f.spec] for v in extract(f, t)
        } == {f.value}

    def singles(self, kind: str, index: int) -> None:
        group = plan(index, self.rng)
        group.sort(key=lambda k: k[0])
        pool = self.db.pool[kind]
        values = sorted({x.fact.value for x in pool if not re.match("P?REQ-", x.fact.value)})
        self.rng.shuffle(pool)
        pool.sort(key=lambda x: prioritize(x.fact, self.counts))
        for limit in (1, 2, 4, 8):
            for x in pool:
                if not group:
                    return
                n, key = group[-1]
                f = x.fact
                if self.used.count[f.family] >= limit or not suitable(x, n) or not self.unique(f):
                    continue
                if kind == "field" and not unambiguous(f, self.db.texts[f.spec]):
                    continue
                choices = (
                    list(x.local)
                    if kind == "field"
                    else self.rng.sample(values, min(400, len(values)))
                )
                try:
                    row, _ = construct(x, choices, n, key, kind == "quantity", 0, self.rng)
                    value = "" if n else assertion(row)
                    a, b = phrases(f, bool(n), len(group))
                    first = Item(f, a.replace("@", value) + suffix(f), row.options, key)
                    second = Item(f, b.replace("@", value) + suffix(f), row.options, key)
                    verify(first, second, None)
                except ValueError:
                    continue
                self.cases.append(Case(first, second, kind))
                self.used.add(first, kind)
                group.pop()
        if group:
            raise ValueError(f"{kind} shortfall {len(group)}")

    def doubles(self) -> None:
        groups: dict[tuple[str, str], list[Fact]] = defaultdict(list)
        for k in ("actor", "definition"):
            for x in self.db.pool[k]:
                f = x.fact
                if suitable(x, 0) and len(f.stem.split()) <= 18 and self.used.available(f):
                    groups[f.spec, k].append(f)
        batches = list(groups.values())
        self.rng.shuffle(batches)
        batches.sort(key=lambda xs: prioritize(xs[0], self.counts))
        group = plan(3, self.rng)
        for limit in (2, 4, 8, 16):
            for batch in batches:
                if not group:
                    return
                if self.used.count[batch[0].family] >= limit:
                    continue
                self.rng.shuffle(batch)
                first = None
                for f in batch:
                    if first and (
                        first.doc == f.doc
                        or first.key == f.key
                        or first.value.casefold() == f.value.casefold()
                    ):
                        continue
                    if not self.unique(f):
                        continue
                    if first is None:
                        first = f
                        continue
                    a, b = dual(first, f, *group[-1], self.rng)
                    self.cases.append(Case(a, b, "dual", f))
                    self.used.add(a, "dual")
                    self.used.add(Item(f, b.question, b.options, b.answer), "dual")
                    group.pop()
                    break
        if group:
            raise ValueError(f"Dual shortfall {len(group)}")

    def fresh(self) -> None:
        db = next(Path("../data/db").glob("*fts.db"))
        pool = []
        titles = {}
        known: dict[tuple[str, str], set[str]] = defaultdict(set)
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            for d, t in conn.execute("select doc_id,text from bm25_index order by rowid"):
                m = DOCUMENT.fullmatch(d)
                if not m:
                    continue
                family = m[1] + "." + m[2]
                spec = family + (m[3] or "")
                if family in self.db.dev or self.counts[family]:
                    continue
                file = d.split("::")[0]
                if d.endswith("::0"):
                    label = re.search(r"3GPP (TS|TR) (\d{2}\.\d{3}(?:-\d+)?)\b", t[:120])
                    if label and label[2] == spec:
                        titles[file] = label[1]
                for f in citations(d, spec, titles.get(file, "TS"), t):
                    known[spec, f.key].add(f.value)
                    if file in titles:
                        pool.append(f)
        values = sorted({f.value for f in pool})
        self.rng.shuffle(pool)
        group = plan(4, self.rng)
        for f in pool:
            if not group:
                return
            if known[f.spec, f.key] != {f.value} or self.used.count[f.family]:
                continue
            if f.doc in self.used.docs or f.key in self.used.keys:
                continue
            if f.evidence.casefold() in self.used.seen:
                continue
            a, b = source_pair(f, *group[-1], values, self.rng)
            self.db.known[f.spec, f.key].add(f.value)
            self.used.add(a, "reference")
            self.cases.append(Case(a, b, "reference"))
            group.pop()
        if group:
            raise ValueError(f"Citation shortfall {len(group)}")

    def save(self, root: Path) -> None:
        self.rng.shuffle(self.cases)
        facts = [x.a.fact for x in self.cases] + [x.extra for x in self.cases if x.extra]
        separate(facts, self.db.dev, self.db.old)
        for f, t in zip(facts, Documents(DATABASE).read([f.doc for f in facts]), strict=True):
            if not t or f.evidence not in t:
                raise ValueError("Missing evidence")
        blocked = {
            parse(q.question).stem.casefold()
            for q in Dataset.load(root.parent / "data/Test.csv").questions
        }
        for name, items in (
            ("p17blind", [x.a for x in self.cases]),
            ("p17rewrite", [x.b for x in self.cases]),
        ):
            questions = {parse(x.question).stem.casefold() for x in items}
            if len(questions) != 200 or questions & blocked:
                raise ValueError("Overlap")
            blocked.update(questions)
            folder = root / name
            export(folder, items)
            prior = [self.counts[x.fact.family] for x in items]
            fields = {
                "prior": [self.counts[x.fact.family] for x in items],
                "strata": [x.topic for x in self.cases],
                "extras": [asdict(x.extra) if x.extra else None for x in self.cases],
            }
            for k, values in fields.items():
                (folder / (k + ".json")).write_text(json.dumps(values) + "\n")
            info = profile(Dataset.load(folder).questions)
            info.update(
                families=len(self.used.count),
                prior_facts=len(self.db.old),
                unused=sum(not n for n in prior),
                rare=sum(n <= 2 for n in prior),
                sources=len(facts),
            )
            (folder / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
            print(name, info, flush=True)


if __name__ == "__main__":
    root = Path("../runs")
    dev, old = earlier(root)
    db = Inventory(old, dev)
    db.scan()
    bank = Bank(db)
    bank.fresh()
    print("New family citations", len(bank.cases), flush=True)
    for i, k in enumerate(("quantity", "field", "actor")):
        bank.singles(k, i)
        print(k, len(bank.cases), flush=True)
    bank.doubles()
    bank.save(root)
