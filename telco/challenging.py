import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from decimal import Decimal
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
from random import Random

from telco.fresh import Example, pool_text, prior, wording
from telco.synthesis import Fact, Item, Registry, export
from telco.tabular import TABLE


def alternatives(x: Example, values: list[str], rng: Random) -> list[str]:
    f = x.fact
    if f.kind == "quantity":
        n, u = f.value.split()
        unit = Decimal(1).scaleb(-len(n.partition(".")[2]))
        step = max(unit, (Decimal(n) / 10).quantize(unit))
        return [
            format((Decimal(n) + step * k).normalize(), "f") + " " + u
            for k in (-1, 1, -2, 2, 3)
            if Decimal(n) + step * k > 0
        ][:3]
    target = f.value.casefold()
    local = {y.casefold() for y in x.local}
    candidates = {
        v.casefold(): v
        for v in [*values, *x.local]
        if v.strip()
        and v.casefold() != target
        and v.casefold() not in f.evidence.casefold()
        and bool(re.match(r"P?REQ-", v)) == bool(re.match(r"P?REQ-", f.value))
        and '"' not in v
    }

    def key(v: str) -> tuple[int, float]:
        words = set(target.split())
        match = len(words & set(v.split())) / max(len(words), len(v.split()))
        return (
            int(v in local),
            match
            + SequenceMatcher(None, v, target).ratio()
            - 0.12 * abs(len(v.split()) - len(words)),
        )

    keys = sorted(candidates)
    rng.shuffle(keys)
    return [candidates[k] for k in sorted(keys, key=key, reverse=True)[:3]]


def subject(f: Fact) -> str:
    if f.kind == "definition":
        if re.match(r"P?REQ-", f.value):
            return f'the requirement identifier for "{f.stem}"'
        return f'the term defined by "{wording(f.stem)}"'
    if f.kind == "actor":
        return f"the entity required to {wording(f.stem)}"
    if f.kind == "field":
        title, column = f.stem.rsplit('", column "', 1)
        title, key = title.rsplit(' "', 1)
        m = TABLE.search(title)
        if not m:
            raise ValueError("Missing table")
        return f'the "{column[:-1]}" entry for "{key}" in {m[0]}'
    return 'the missing measurement in "' + f.stem.replace("____", "[value]") + '"'


def create(x: Example, pool: list[str], answer: str, i: int, rng: Random) -> Item:
    f = x.fact
    others = alternatives(x, pool, rng)
    if len(others) != 3:
        raise ValueError("Insufficient distractors")
    value = f.value
    key = subject(f)
    options: dict[str, str] = {}
    if answer in tuple("ABCD"):
        others.insert("ABCD".index(answer), value)
        options = dict(zip("ABCD", others, strict=True))
        question = (
            f"Which choice gives {key}?",
            f"Identify {key}.",
            f"What is {key}?",
            f"Find {key}. Which option matches?",
        )[i % 4]
    else:
        pos = value if answer == "TRUE" else others[0]
        neg = others[0] if answer == "TRUE" else value
        question = (
            f'According to the specification, {key} is "{pos}".',
            f'It is incorrect to give "{neg}" as {key}.',
            f'For {key}, the stated answer is not "{neg}".',
            f'"{pos}" is {key}.',
        )[i % 4]
    return Item(f, question + f" (According to 3GPP {f.standard} {f.spec})", options, answer)


def verify(q: Item) -> None:
    value = q.fact.value
    if q.options:
        if len(set(q.options.values())) != 4 or q.options[q.answer] != value:
            raise ValueError("Incorrect option")
        return
    query = q.question.rsplit(" (", 1)[0]
    if query.startswith("It is incorrect"):
        true = not query.startswith(f'It is incorrect to give "{value}" as ')
    elif query.startswith("For "):
        true = not query.endswith(f'not "{value}".')
    elif query.startswith('"'):
        true = query.startswith(f'"{value}" is ')
    else:
        true = query.endswith(f'is "{value}".')
    if true != (q.answer == "TRUE"):
        raise ValueError("Incorrect key")


def allocate(pool: list[Example], old: set[Fact], count: int) -> list[Item]:
    if count not in (80, 120, 200):
        raise ValueError("Invalid sample size")
    rng = Random(17003 + count)
    reg = Registry()
    for f in sorted(old, key=lambda x: (x.doc, x.key)):
        reg.accept(f)
    prior_docs = {x.doc for x in old}
    prior_keys = {x.key for x in old}
    used: Counter[str] = Counter()
    chosen: list[Item] = []
    rng.shuffle(pool)
    labels = list("ABCD") * (count // 8) + ["TRUE", "FALSE"] * (count // 4)
    rng.shuffle(labels)
    for k, quota in (
        ("quantity", count // 5),
        ("actor", count // 5),
        ("field", count // 4),
        ("definition", count),
    ):
        group = [x for x in pool if x.fact.kind == k]
        values = sorted({x.fact.value for x in group})
        before = len(chosen)
        while group and len(chosen) < count and len(chosen) < before + quota:
            idx = min(range(len(group)), key=lambda j: used[group[j].fact.family])
            x = group.pop(idx)
            f = x.fact
            if (
                used[f.family] >= 6
                or f.doc in prior_docs
                or f.key in prior_keys
                or not reg.accept(f)
            ):
                continue
            try:
                row = create(x, values, labels[len(chosen)], rng.randrange(4), rng)
            except ValueError:
                continue
            verify(row)
            chosen.append(row)
            used[f.family] += 1
        print(k, len(chosen) - before, flush=True)
    if len(chosen) != count or len({q.question for q in chosen}) != count:
        raise ValueError(f"Shortfall {len(chosen)}")
    rng.shuffle(chosen)
    return chosen


def glossary(doc: str, spec: str, standard: str, text: str) -> list[Example]:
    result = []
    for raw in text.splitlines():
        line = raw.strip()
        m = re.fullmatch(
            r"\*\*([A-Za-z0-9][A-Za-z0-9 /()-]{1,54}):\*\*"
            r' ([A-Za-z][^*\[\]{}<>#;:|"\u2014]{15,200})',
            line,
        )
        if (
            not m
            or ("(" in line and line.count("(") != line.count(")"))
            or line.endswith((",", ":", "-"))
        ):
            continue
        if not re.match("P?REQ-", m[1]) and re.search(
            r"\b(?:see|defined in|refer to|according"
            r" to|step|example|note|purpose|description|output|input|this|above|below|these|"
            r"shall|should|specified"
            r" in|prerequisite|clause|table|operation name|test name|result|editor|precondition)\b",
            line,
            re.IGNORECASE,
        ):
            continue
        if m[1].casefold() in m[2].casefold() or re.search(
            r"\b(?:see|clause|this|these|previous|above|below|respectively)\b", m[2], re.IGNORECASE
        ):
            continue
        result.append(
            Example(Fact(doc, spec, "definition", m[2].rstrip("."), m[1], line, standard), ())
        )
    return result


def build(root: Path, db: Path, out: Path) -> None:
    used, dev, old = prior(root)
    for subset in ("natural", "practice"):
        for json_line in (root / "p9set" / subset / "provenance.jsonl").read_text().splitlines():
            raw = json.loads(json_line)
            raw.pop("ID")
            f = Fact(**raw)
            old.add(f)
            used.add(f.family)
    reserve = {
        json.loads(line)["spec"].split("-")[0]
        for line in (root / "bank04/holdout/provenance.jsonl").read_text().splitlines()
    } - dev
    pools: dict[str, list[Example]] = defaultdict(list)
    known: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    titles = {}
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
            family = spec.split("-")[0]
            if family in dev:
                name = "practice"
            elif family not in used:
                name = "blind"
            elif family in reserve:
                name = "reserve"
            else:
                continue
            examples = [*pool_text(doc, text, standard, spec), *glossary(doc, spec, standard, text)]
            for x in examples:
                f = x.fact
                known[f.spec, f.kind, f.key].add(f.value)
                pools[name].append(x)
    summary: dict[str, dict[str, object]] = {}
    groups = {}
    for name, n in (("blind", 120), ("reserve", 80), ("practice", 80)):
        pool = [x for x in pools[name] if len(known[x.fact.spec, x.fact.kind, x.fact.key]) == 1]
        rows = allocate(pool, old, n)
        families = {x.fact.family for x in rows}
        if name != "practice" and dev & families:
            raise ValueError("Development overlap")
        if name == "blind" and used & families:
            raise ValueError("Family leak")
        old.update(x.fact for x in rows)
        groups[name] = rows
        summary[name] = {
            "families": len(families),
            "labels": dict(Counter(x.answer for x in rows)),
            "topics": dict(Counter(x.fact.kind for x in rows)),
            "requirements": sum(bool(re.match("P?REQ-", x.fact.value)) for x in rows),
        }
    out.mkdir()
    for name, rows in groups.items():
        export(out / name, rows)
        summary[name]["hashes"] = {
            p.name: sha256(p.read_bytes()).hexdigest() for p in sorted((out / name).iterdir())
        }
    print(summary)
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.out.parent, next(Path("../data/db").glob("*fts.db")), args.out)
