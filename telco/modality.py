import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from random import Random

from telco.fresh import prior
from telco.synthesis import DOCUMENT, Fact, Item, export

WORDS = ("shall", "must", "may", "should")
PATTERN = re.compile(
    r"(The [a-zA-Z0-9 -]{2,48}) (shall|must|may|should) ([a-z][a-zA-Z0-9 /()-]{15,100})\."
)
BLOCK = re.compile(
    r"\b(?:not|otherwise|such|these|if|unless|following|above|below|this|except|that|shall|may|"
    r"must|should|either|only"
    r" when)\b",
    re.IGNORECASE,
)
STRENGTH = {
    "must": "a requirement",
    "shall": "a requirement",
    "may": "a permission",
    "should": "a recommendation",
}


@dataclass(frozen=True)
class Rule:
    subject: str
    word: str
    action: str

    def fact(self, doc: str, spec: str, standard: str) -> Fact:
        stem = f"{self.subject} ____ {self.action}."
        return Fact(doc, spec, "actor", stem, self.word, stem.replace("____", self.word), standard)


def parse_rule(line: str) -> Rule | None:
    m = PATTERN.fullmatch(line)
    if not m or BLOCK.search(m[1] + " " + m[3]) or m[3].count("(") != m[3].count(")"):
        return None
    return Rule(m[1], m[2], m[3])


def split(family: str, used: set[str], dev: set[str]) -> str | None:
    return "practice" if family in dev else None if family in used else "blind"


def design(n: int) -> list[tuple[str, str, str, str]]:
    if n not in (80, 200):
        raise ValueError("Unsupported size")
    half = n // 20
    first = ["shall"] * (half - 1) + ["must"]
    other = ["should"] * (half // 4) + ["may"] * (half - half // 4)
    slots = []
    for kind in ("direct", "single", "double", "force"):
        for truth in ("TRUE", "FALSE"):
            for a, b in zip(first, other, strict=True):
                for actual, wrong in ((a, b), (b, a)):
                    same = (truth == "TRUE") != (kind == "single")
                    slots.append((kind, actual, actual if same else wrong, truth))
    for j in range(2):
        for i, v in enumerate(first + other):
            slots.append(("choice", v, v, "ABCD"[(i + j) % 4]))
    return slots


def formulate(f: Fact, kind: str, word: str, label: str, rng: Random, blind: bool = False) -> Item:
    citation = f" (According to 3GPP {f.standard} {f.spec})"
    assert f.stem.replace("____", f.value) == f.evidence
    if kind == "choice":
        options = [w for w in WORDS if w != f.value]
        rng.shuffle(options)
        options.insert("ABCD".index(label), f.value)
        ask = (
            "Which modal occurs in the original sentence"
            if blind
            else "Which word completes the quotation exactly"
        )
        return Item(
            f, f'{ask} "{f.stem}"?' + citation, dict(zip("ABCD", options, strict=True)), label
        )
    match = word == f.value
    if kind == "force":
        match = STRENGTH[word] == STRENGTH[f.value]
        stem = f'The missing modal in "{f.stem}" expresses {STRENGTH[word]}.'
        if blind:
            stem = f'In "{f.stem}", the omitted verb has the force of {STRENGTH[word]}.'
    elif kind == "direct":
        stem = (
            f'The exact word in "{f.stem}" is "{word}".'
            if not blind
            else f'The standard uses "{word}" to fill the gap in "{f.stem}"'
        )
    elif kind == "single":
        match = not match
        stem = (
            f'It is incorrect to supply "{word}" in "{f.stem}"'
            if not blind
            else f'The omitted word in "{f.stem}" is not "{word}".'
        )
    elif kind == "double":
        stem = (
            f'It is not true that the missing word in "{f.stem}" is not "{word}".'
            if not blind
            else f'It is incorrect to say that "{word}" does not fill the blank in "{f.stem}"'
        )
    else:
        raise ValueError(kind)
    if label != ("TRUE" if match else "FALSE"):
        raise ValueError("Invalid polarity")
    return Item(f, stem + citation, {}, label)


def history(root: Path) -> tuple[set[str], set[str], set[Fact]]:
    used, dev, old = prior(root)
    for folder in (
        "p8bank3/practice",
        "p9set/practice",
        "p9set/natural",
        "p10set/practice",
        "p10set/blind",
        "p10set/reserve",
        "p10probes",
    ):
        for line in (root / folder / "provenance.jsonl").read_text().splitlines():
            raw = json.loads(line)
            raw.pop("ID")
            f = Fact(**raw)
            old.add(f)
            used.add(f.family)
            if folder.endswith("practice"):
                dev.add(f.family)
    return used, dev, old


def collect(root: Path) -> dict[str, list[Fact]]:
    used, dev, old = history(root)
    exclude = {f.doc for f in old}
    keys = {f.key for f in old}
    blocked = {f.evidence.casefold() for f in old}
    observed: dict[tuple[str, str], set[str]] = defaultdict(set)
    pool: dict[str, list[Fact]] = defaultdict(list)
    db = next(Path("../data/db").glob("*fts.db"))
    titles: dict[str, tuple[str, str]] = {}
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
            name = split(spec.split("-")[0], used, dev)
            ref = DOCUMENT.fullmatch(doc)
            if not name or not ref or spec != ref[1] + "." + ref[2] + (ref[3] or ""):
                continue
            for line in re.split(r"(?<=\.) |\n", text):
                rule = parse_rule(line.strip())
                if not rule:
                    continue
                f = rule.fact(doc, spec, standard)
                observed[spec, f.key].add(f.value)
                if (
                    f.doc not in exclude
                    and f.key not in keys
                    and f.evidence.casefold() not in blocked
                ):
                    pool[name].append(f)
    return {k: [f for f in rows if len(observed[f.spec, f.key]) == 1] for k, rows in pool.items()}


def build(out: Path) -> None:
    pool = collect(out.parent)
    used: set[str] = set()
    docs: set[str] = set()
    rng = Random(3112027)
    dataset = {}
    summary = {}
    for name, n in (("blind", 200), ("practice", 80)):
        counts: Counter[str] = Counter()
        items: list[tuple[Item, str]] = []
        rows = pool[name]
        rng.shuffle(rows)
        demand = design(n)
        rng.shuffle(demand)
        for style, value, claim, label in sorted(
            demand, key=lambda x: ("must", "should", "may", "shall").index(x[1])
        ):
            candidates = [
                f for f in rows if f.value == value and f.key not in used and f.doc not in docs
            ]
            if not candidates:
                raise ValueError((name, value, len(items)))
            f = min(candidates, key=lambda x: counts[x.family])
            item = formulate(f, style, claim, label, rng, name == "blind")
            counts[f.family] += 1
            used.add(f.key)
            docs.add(f.doc)
            items.append((item, style))
        rng.shuffle(items)
        dataset[name] = items
        summary[name] = {
            "families": len(counts),
            "peak_family": max(counts.values()),
            "operators": dict(Counter(x.fact.value for x, _ in items)),
            "labels": dict(Counter(x.answer for x, _ in items)),
        }
    out.mkdir()
    for name, items in dataset.items():
        export(out / name, [x for x, _ in items])
        (out / name / "strata.json").write_text(json.dumps([k for _, k in items]) + "\n")
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
