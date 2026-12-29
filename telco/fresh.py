import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from random import Random

from telco.ambiguity import reject
from telco.blind import numeric_facts
from telco.integrity import flags
from telco.spans import cells, parse
from telco.synthesis import DOCUMENT, OLD, Fact, Item, Registry, export, extract, sentences
from telco.tabular import TABLE


@dataclass(frozen=True)
class Example:
    fact: Fact
    local: tuple[str, ...]


def prior(root: Path) -> tuple[set[str], set[str], set[Fact]]:
    used = set(OLD)
    dev = set()
    facts: set[Fact] = set()
    for part in (
        "bank04/dev",
        "bank04/holdout",
        "p7pairs/close",
        "p8bank3/blind",
        "p8bank3/practice",
    ):
        for line in (root / part / "provenance.jsonl").read_text().splitlines():
            raw = json.loads(line)
            raw.pop("ID")
            f = Fact(**raw)
            facts.add(f)
            used.add(f.family)
            if part == "bank04/dev":
                dev.add(f.family)
    return used, dev, facts


def tabular(doc: str, text: str, standard: str, spec: str) -> Iterator[Example]:
    tables: dict[tuple[str, str], list[str]] = defaultdict(list)
    if "|" not in text or not TABLE.search(text):
        return
    for s in parse(text):
        if (
            s.header
            and TABLE.search(s.caption)
            and len(s.caption) < 145
            and not re.search(r"[<>{}|\u2014]", s.caption)
        ):
            tables[s.caption, s.header].append(s.body)
    for (heading, header), lines in tables.items():
        labels = cells(header)
        keys = [cells(line)[0].lower() for line in lines]
        if len(set(keys)) != len(keys) or not re.fullmatch(r"[a-zA-Z][\w ./()-]{0,40}", labels[0]):
            continue
        for i, col in enumerate(labels[1:], 1):
            if labels.count(col) != 1 or not re.fullmatch(r"[a-zA-Z][\w ./()-]{0,36}", col):
                continue
            entries = [(cells(row_text)[0], cells(row_text)[i], row_text) for row_text in lines]
            valid = [
                (k, v, row_text)
                for k, v, row_text in entries
                if 1 <= len(k) <= 55
                and 1 <= len(v) <= 60
                and len(row_text) < 210
                and not re.search(
                    r'[*\\<>{}"$;]|\u2014|reserved|n/a|note\b|\.{3}', k + v, re.IGNORECASE
                )
                and re.search(r"\w", v)
                and re.search(r"\w", k)
            ]
            for k, v, row_text in valid:
                if k.casefold() == v.casefold():
                    continue
                choices = sorted({w for _, w, _ in valid if w.casefold() != v.casefold()})
                if not choices:
                    continue
                stem = f'{heading.strip("*# ")}, {labels[0]} "{k}", column "{col}"'
                yield Example(Fact(doc, spec, "field", stem, v, row_text, standard), tuple(choices))


def pool_text(doc: str, text: str, standard: str, spec: str) -> Iterator[Example]:
    m = DOCUMENT.fullmatch(doc)
    if not m or m[1] + "." + m[2] + (m[3] or "") != spec:
        return
    yield from tabular(doc, text, standard, spec)
    for f in (*extract(doc, text, standard), *numeric_facts(doc, spec, standard, text)):
        if f.kind not in {"definition", "quantity"} or reject(f) or flags(f, {f.value}):
            continue
        if re.search(
            r"\b(?:such|otherwise|thereof|this|above|below|they|its|these|shall not be used"
            r" as|etc|e\.g|i\.e)\b|\d,\d|[~\u2014]",
            f.stem,
            re.IGNORECASE,
        ):
            continue
        if f.kind == "quantity" and (
            not f.value.split()[0].replace(".", "").isdigit()
            or Decimal(f.value.split()[0]) <= 0
            or not re.fullmatch(
                r"[\d.]+"
                r" (?:bits|octets|bytes|ms|seconds|s|minutes|hours|MHz|kHz|Hz|km|frames|slots|"
                r"symbols)",
                f.value,
            )
        ):
            continue
        yield Example(f, ())
    if " shall " not in text:
        return
    for line in sentences(text):
        a = re.fullmatch(r"The ([A-Z][A-Z0-9-]{1,14}) shall ([a-z].{19,145})\.", line.strip())
        if not a or re.search(
            r"\b(?:he|it|this|above|below|these|following|that"
            r" case|such|previous|step|etc|e\.g|i\.e)\b|[*|<>;{}$\\#\[\]\u2014]",
            a[2],
            re.IGNORECASE,
        ):
            continue
        if (
            a[2].startswith(("not ", "be ", "have "))
            or a[1] in a[2]
            or a[2].count("(") != a[2].count(")")
        ):
            continue
        yield Example(Fact(doc, spec, "actor", a[2], a[1], line.strip(), standard), ())


def wording(text: str) -> str:
    substitutions = {
        "in order to": "to",
        "prior to": "before",
        "following receipt of": "after receiving",
        "shall": "must",
        "in the event that": "if",
        "subsequent to": "after",
        "is required to": "must",
        "utilizes": "uses",
        "by means of": "using",
        "in accordance with": "according to",
        "transmit": "send",
        "indicate": "signal",
        "retrieve": "obtain",
        "inform": "notify",
        "perform": "carry out",
    }
    for a, b in substitutions.items():
        text = re.sub(r"\b" + a + r"\b", b, text)
    return text


def form(f: Fact, wrong: list[str], label: str, i: int, rng: Random) -> Item:
    mc = label in tuple("ABCD")
    true = label == "TRUE"
    opts: dict[str, str] = {}
    if mc:
        choices = wrong[:3]
        rng.shuffle(choices)
        choices.insert("ABCD".index(label), f.value)
        opts = dict(zip("ABCD", choices, strict=True))
    value = f.value if true else wrong[0]
    inverse = wrong[0] if true else f.value
    a = wording(f.stem)
    if f.kind == "actor":
        phrases = (
            (
                f"Who has to {a}?",
                f"Which entity must {a}?",
                f"Whose responsibility is it to {a}?",
                f"Which component is instructed to {a}?",
            )
            if mc
            else (
                f"The {f.value} must {'not ' if not true else ''}{a}.",
                f"The {value} is required to {a}.",
                f"It is not optional for the {value} to {a}.",
                f"The obligation to {a} falls on the {value}.",
            )
        )
    elif f.kind == "definition":
        phrases = (
            (
                f'What is the technical term for "{a}"?',
                f"Which entry in the glossary fits this description? {a}.",
                f"How does the standard name the following concept? {a}.",
                f'Which term best matches "{a}"?',
            )
            if mc
            else (
                f'The definition of "{value}" is "{a}".',
                f'The following description does not define "{inverse}": {a}.',
                f'"{a}" is how the document describes "{value}".',
                f'Calling "{a}" a case of "{value}" matches the glossary.',
            )
        )
    elif f.kind == "field":
        table, rest = f.stem.rsplit('", column "', 1)
        title, key = table.rsplit(' "', 1)
        column = rest.rstrip('"')
        tab = TABLE.search(title)
        if not tab:
            raise ValueError("Missing table name")
        name = tab[0]
        phrases = (
            (
                f'In {name}, what is the {column} for "{key}"?',
                f'Look up "{key}" in {name}. Which {column} is listed?',
                f'Which entry under "{column}" corresponds to "{key}" in {name}?',
                f'What does {name} give for "{key}" under "{column}"?',
            )
            if mc
            else (
                f'{name} lists "{value}" under "{column}" for "{key}".',
                f'For "{key}" in {name}, the {column} is not "{inverse}".',
                f'In {name}, "{key}" maps to "{value}" in the {column} column.',
                f'Reading across the "{key}" row of {name} gives "{value}" for "{column}".',
            )
        )
    else:
        blank = a.replace("____", "[value]")
        phrases = (
            (
                f"Which measurement fits here? {blank}",
                f"What value belongs in the following statement? {blank}",
                f"Which figure does the specification use? {blank}",
                f"Supply the missing quantity. {blank}",
            )
            if mc
            else (
                a.replace("____", value),
                f'The missing figure in "{blank}" is not {inverse}.',
                f'The standard gives {value} for the missing quantity in "{blank}".',
                f"Using {value} in place of [value] preserves the stated figure. {blank}",
            )
        )
    suffix = ["According to 3GPP", "As per 3GPP"][rng.randrange(2)]
    return Item(f, f"{phrases[i % 4]} ({suffix} {f.standard} {f.spec})", opts, label)


def draw(items: list[Example], old: set[Fact], count: int) -> list[Item]:
    rng = Random(9027)
    registry = Registry()
    for f in sorted(old, key=lambda x: x.doc):
        registry.accept(f)
    used: Counter[str] = Counter()
    choices: list[Item] = []
    quotas = (56, 24, 40, 80) if count == 200 else (24, 16, 16, 24)
    rng.shuffle(items)
    for k, n in zip(("field", "quantity", "actor", "definition"), quotas, strict=True):
        group = [e for e in items if e.fact.kind == k]
        values = sorted({e.fact.value for e in group})
        plan = list("ABCD") * (n // 8) + ["TRUE", "FALSE"] * (n // 4)
        rng.shuffle(plan)
        print(k, n, len(group), len({e.fact.family for e in group}), flush=True)
        for i, label in enumerate(plan):
            while group:
                idx = min(range(len(group)), key=lambda j: used[group[j].fact.family])
                row = group.pop(idx)
                f = row.fact
                if used[f.family] >= 5:
                    break
                options = [
                    v
                    for v in values
                    if v.lower() not in f.evidence.lower()
                    and f.value.lower() not in v.lower()
                    and abs(len(v.split()) - len(f.value.split())) <= 1
                ]
                rng.shuffle(options)
                if k == "quantity":
                    num, u = f.value.split()
                    options = [
                        format((Decimal(num) * factor).normalize(), "f") + " " + u
                        for factor in rng.sample(
                            [
                                Decimal("0.5"),
                                Decimal("0.75"),
                                Decimal("1.5"),
                                Decimal(2),
                                Decimal(4),
                            ],
                            3,
                        )
                    ]
                elif k == "field":
                    local = list(row.local)
                    rng.shuffle(local)
                    options = [*local, *sorted(options, key=lambda w: abs(len(w) - len(f.value)))]
                unique = {v.casefold(): v for v in options if v.casefold() != f.value.casefold()}
                if len(unique) < 3 or not registry.accept(f):
                    continue
                choices.append(form(f, list(unique.values()), label, i, rng))
                used[f.family] += 1
                break
            else:
                raise ValueError(f"Shortfall {k} at {i}")
            if (
                len(choices)
                != sum(quotas[: ("field", "quantity", "actor", "definition").index(k)]) + i + 1
            ):
                raise ValueError("Family limit")
    if len(choices) != count or len({q.question for q in choices}) != count:
        raise ValueError("Invalid size")
    rng.shuffle(choices)
    return choices


def build(root: Path, db: Path, out: Path) -> None:
    used, dev, old = prior(root)
    pools: dict[str, list[Example]] = defaultdict(list)
    known: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    titles: dict[str, tuple[str, str]] = {}
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for doc, text in conn.execute("SELECT doc_id,text FROM bm25_index ORDER BY rowid"):
            fn = doc.split("::")[0]
            if doc.endswith("::0"):
                m = re.search(r"3GPP (TS|TR) (\d{2}\.\d{3}(?:-\d+)?)\b", text[:120])
                if m:
                    titles[fn] = (m[1], m[2])
            if fn not in titles:
                continue
            standard, spec = titles[fn]
            family = spec.split("-")[0]
            if family in dev:
                name = "practice"
            elif family not in used:
                name = "natural"
            else:
                continue
            for row in pool_text(doc, text, standard, spec):
                f = row.fact
                known[f.spec, f.kind, f.key].add(f.value)
                pools[name].append(row)
    summary = {}
    out.mkdir()
    for name, n in (("natural", 200), ("practice", 80)):
        pool = [x for x in pools[name] if len(known[x.fact.spec, x.fact.kind, x.fact.key]) == 1]
        print(name, Counter(x.fact.kind for x in pool), flush=True)
        questions = draw(pool, old, n)
        folder = out / name
        export(folder, questions)
        families = {x.fact.family for x in questions}
        if name == "natural" and families & used:
            raise ValueError("Overlap")
        old.update(x.fact for x in questions)
        summary[name] = {
            "families": len(families),
            "labels": dict(Counter(x.answer for x in questions)),
            "kinds": dict(Counter(x.fact.kind for x in questions)),
            "sha256": {
                p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())
            },
        }
        print(summary[name])
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(Path("../runs"), next(Path("../data/db").glob("*fts.db")), args.out)
