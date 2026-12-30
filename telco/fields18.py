import re
import sqlite3
from collections import defaultdict
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from random import Random

from telco.bank13 import Inventory
from telco.bank16 import unambiguous
from telco.bank17 import Bank, Case, suitable
from telco.fresh import Example
from telco.language17 import phrases, plan, suffix, verify
from telco.spans import cells, parse
from telco.synthesis import DOCUMENT, Fact, Item


def extract(doc: str, spec: str, standard: str, text: str) -> Iterator[Example]:
    tables: dict[str, list[str]] = defaultdict(list)
    for row in parse(text):
        if row.header:
            tables[row.header].append(row.body)
    for header, lines in tables.items():
        names = cells(header)
        keys = [cells(t)[0].casefold() for t in lines]
        if len(set(keys)) != len(keys):
            continue
        for i, name in enumerate(names):
            if not i or not re.fullmatch(r"[a-zA-Z][\w ./()-]{1,34}", name):
                continue
            entries = [(cells(t)[0], cells(t)[i], t) for t in lines]
            valid = [
                (key, v, line)
                for key, v, line in entries
                if re.fullmatch(r"[a-zA-Z][\w .()/-]{3,48}", key)
                and re.fullmatch(r"[\w][\w .()/-]{0,40}", v)
                and not re.search(r"\b(?:reserved|note|n/a)\b", key + " " + v, re.IGNORECASE)
                and len(line) < 210
                and v.casefold() != key.casefold()
            ]
            for key, v, line in valid:
                choices = sorted({w for _, w, _ in valid if w.casefold() != v.casefold()})
                if choices:
                    desc = f'Row "{key}", column "{name}"'
                    yield Example(Fact(doc, spec, "field", desc, v, line, standard), tuple(choices))


def verify_row(f: Fact, text: str) -> set[str]:
    parts = re.findall('"([^"]+)"', f.stem)
    if len(parts) != 2 or parts[0].casefold() not in text.casefold():
        return set()
    key, col = parts
    values = set()
    for row in parse(text):
        if not row.header:
            continue
        labels = cells(row.header)
        data = cells(row.body)
        if data[0] == key and labels.count(col) == 1:
            values.add(data[labels.index(col)])
    return values


class Expanded(Inventory):
    def scan(self) -> None:
        super().scan()
        titles = {}
        pool = []
        db = next(Path("../data/db").glob("*fts.db"))
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            for doc, text in conn.execute("select doc_id,text from bm25_index order by rowid"):
                m = DOCUMENT.fullmatch(doc)
                if not m:
                    continue
                spec = m[1] + "." + m[2] + (m[3] or "")
                if spec not in self.texts:
                    continue
                file = doc.split("::")[0]
                if doc.endswith("::0"):
                    match = re.search(r"3GPP (TS|TR) (\d{2}\.\d{3}(?:-\d+)?)\b", text[:120])
                    if match and match[2] == spec:
                        titles[file] = match[1]
                if file not in titles or "|" not in text:
                    continue
                for item in extract(doc, spec, titles[file], text):
                    self.known[spec, item.fact.key].add(item.fact.value)
                    pool.append(item)
        self.pool["field"] = pool
        print("Rows with available distractors", len(pool))


class ExpandedBank(Bank):
    def unique(self, f: Fact) -> bool:
        if f.kind != "field":
            return super().unique(f)
        return self.used.available(f) and {
            v for t in self.db.texts[f.spec] for v in verify_row(f, t)
        } == {f.value}

    def singles(self, kind: str, index: int) -> None:
        if kind != "field":
            super().singles(kind, index)
            return
        group = sorted(plan(index, self.rng), key=lambda p: p[0])
        pool = self.db.pool[kind]
        self.rng.shuffle(pool)
        pool.sort(key=lambda x: self.counts[x.fact.family])
        for limit in (1, 2, 4, 8):
            for x in pool:
                if not group:
                    return
                n, key = group[-1]
                f = x.fact
                if self.used.count[f.family] >= limit or not suitable(x, n):
                    continue
                if not self.unique(f) or not unambiguous(f, self.db.texts[f.spec]):
                    continue
                try:
                    case = pair(x, n, key, len(group), self.rng)
                except ValueError:
                    continue
                self.cases.append(case)
                self.used.add(case.a, kind)
                group.pop()
        if group:
            raise ValueError("Insufficient distinct table rows")


def pair(x: Example, n: int, key: str, i: int, rng: Random) -> Case:
    f = x.fact
    choices = {v.casefold(): v for v in x.local if v.casefold() not in f.evidence.casefold()}
    values = rng.sample(list(choices.values()), max(n - 1, 1))
    value = ""
    options = {}
    if n:
        values.insert("ABCDE".index(key), f.value)
        options = dict(zip("ABCDE"[:n], values, strict=True))
    else:
        value = f.value if key == "TRUE" else values[0]
    a, b = (
        Item(f, t.replace("@", value) + suffix(f), options, key) for t in phrases(f, bool(n), i)
    )
    verify(a, b, None)
    return Case(a, b, "field")
