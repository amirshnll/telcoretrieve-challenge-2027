import json
import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import closing
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path

from telco.audit15 import rows
from telco.audit17 import extras
from telco.bank18 import history
from telco.bank20 import PREVIOUS
from telco.meaning import VALUE
from telco.spans import cells, parse
from telco.synthesis import DOCUMENT, Fact, sentences

ROOT = Path("../runs")
BANKS = (*PREVIOUS, "p20bank/primary", "p20confirm", "p21bank/transfer")
RULE = re.compile(
    r"(?:(If|When|Upon|After|Before|Unless|Once|During) ([^,]{8,110}), )?"
    r"[Tt]he ([A-Z][A-Z0-9-]{1,14}) (shall|must) ([a-z].{15,145})\."
)
GLOSS = re.compile(r"\*\*([A-Za-z][\w /()-]{3,48}):\*\* ([A-Za-z].{30,133})\.")


@dataclass(frozen=True)
class Atom:
    kind: str
    stem: str
    value: str
    evidence: str


def extract(text: str) -> Iterator[Atom]:
    for s in sentences(text):
        line = s.strip()
        if not 35 <= len(line) <= 215 or "|" in line or ". " in line or not line.endswith("."):
            continue
        if g := GLOSS.fullmatch(line):
            if g[1].casefold() not in g[2].casefold() and "*" not in g[2]:
                yield Atom("gloss", g[2], g[1], line)
            continue
        if "*" in line or re.search(
            r"\b(?:above|following|below|example|note|see)\b", line, re.IGNORECASE
        ):
            continue
        m = RULE.fullmatch(line)
        if m and m[3] not in m[4] + m[5] and not m[5].startswith("be "):
            prefix = m[1] or ""
            kind = "rule"
            if prefix:
                kind = "condition" if prefix in ("If", "When", "Unless") else "sequence"
            stem = line.replace("he " + m[3] + " " + m[4], "he @ " + m[4], 1)
            if stem.count("@") == 1 and m[3] not in stem:
                yield Atom(kind, stem, m[3], line)
        numbers = list(VALUE.finditer(line))
        if len(numbers) != 1 or not re.search(r"\b(?:shall|must|is|are|has|contains)\b", line):
            continue
        v = numbers[0]
        if (
            v[1].isdigit()
            and 0 < int(v[1]) <= 1000000
            and " " in v[0]
            and not re.search(
                r"\b(?:or|range|between|approximately|these|either)\b", line, re.IGNORECASE
            )
            and not line.startswith(("/", "-"), v.end())
            and "@" not in line
            and not line.startswith(("It ", "This ", "They ", "The following "))
        ):
            yield Atom("number", line.replace(v[0], "@"), v[0], line)


def tables(text: str) -> Iterator[Atom]:
    prev: tuple[str, str] | None = None
    for s in parse(text):
        if not s.header or not s.body.endswith("|"):
            prev = None
            continue
        if prev and prev[0] == s.header:
            a, b = cells(prev[1]), cells(s.body)
            evidence = prev[1] + "\n" + s.body
            if evidence in text and len(evidence) <= 240 and a[0].casefold() != b[0].casefold():
                for j, name in enumerate(cells(s.header)):
                    parts = (a[0], b[0], name, a[j], b[j])
                    if not j or a[j].casefold() == b[j].casefold() or len(set(parts)) < 5:
                        continue
                    if any(not re.fullmatch(r"[A-Za-z0-9][\w .()-]{0,40}", v) for v in parts):
                        continue
                    if min(len(a[0]), len(b[0]), len(name)) < 3 or "reserved" in evidence.lower():
                        continue
                    stem = f'"{a[0]}" and "{b[0]}" in "{name}"'
                    yield Atom("pair", stem, a[j] + " / " + b[j], evidence)
        prev = s.header, s.body


def prior() -> tuple[set[str], set[Fact]]:
    dev, old = history(ROOT)
    for name in BANKS:
        old.update(x.fact for x in rows(ROOT / name))
        if (ROOT / name / "extras.json").exists():
            old.update(x for x in extras(ROOT / name) if x)
    return dev, old


def scan() -> None:
    dev, old = prior()
    docs = {x.doc for x in old}
    keys = {x.key for x in old}
    seen = {x.evidence.casefold() for x in old}
    known: dict[tuple[str, str], set[str]] = defaultdict(set)
    titles = {}
    pool = []
    db = next(Path("../data/db").glob("*fts.db"))
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for doc, text in conn.execute("select doc_id,text from bm25_index order by rowid"):
            m = DOCUMENT.fullmatch(doc)
            if not m:
                continue
            spec = m[1] + "." + m[2] + (m[3] or "")
            if spec.split("-")[0] in dev:
                continue
            file = doc.partition("::")[0]
            if doc.endswith("::0"):
                match = re.search(r"3GPP (TS|TR) (\d{2}\.\d{3}(?:-\d+)?)\b", text[:120])
                if match and match[2] == spec:
                    titles[file] = match[1]
            if file not in titles:
                continue
            for x in chain(extract(text), tables(text) if "|" in text else ()):
                f = Fact(doc, spec, x.kind, x.stem, x.value, x.evidence, titles[file])
                known[spec, f.key].add(f.value)
                if doc not in docs and f.key not in keys and x.evidence.casefold() not in seen:
                    pool.append(f)
    counts: Counter[str] = Counter()
    with (ROOT / "p22pool.jsonl").open("x") as out:
        for f in pool:
            if len(known[f.spec, f.key]) == 1:
                counts[f.kind] += 1
                print(json.dumps(asdict(f)), file=out)
    print(counts)


if __name__ == "__main__":
    scan()
