import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from random import Random

from telco.challenging import allocate, create, glossary, verify
from telco.contrast_audit import extract
from telco.diagnose import DATABASE
from telco.documents import Documents
from telco.fresh import pool_text
from telco.modality import STRENGTH, WORDS, history, parse_rule
from telco.synthesis import DOCUMENT, OLD, Fact, Item, export


def schedule() -> list[tuple[str, str, int]]:
    return [
        (kind, label, i)
        for kind, size in (("double", 40), ("single", 20), ("force", 20), ("choice", 20))
        for i, label in enumerate(
            list("ABCD") * 5 if kind == "choice" else ["TRUE", "FALSE"] * (size // 2)
        )
    ]


def modal_item(f: Fact, kind: str, label: str, i: int, rng: Random) -> Item:
    word = f.value
    other = rng.choice([w for w in WORDS if STRENGTH[w] != STRENGTH[word]])
    value = word if (label == "TRUE") != (kind == "single") else other
    q = f'"{f.stem}"'
    options = {}
    if kind == "choice":
        choices = [w for w in WORDS if w != word]
        rng.shuffle(choices)
        choices.insert("ABCD".index(label), word)
        options = dict(zip("ABCD", choices, strict=True))
        stem = f"Which modal verb reproduces the source wording in {q}?"
    elif kind == "force":
        stem = f"The modal verb deleted from {q} communicates {STRENGTH[value]}."
    elif kind == "single":
        stem = f'The verb removed from {q} is not "{value}".'
    elif kind == "double":
        stem = (
            f'It is false that "{value}" is not the original verb in {q}.',
            f'It is not correct that {q} does not use "{value}" in the blank.',
            f'It is incorrect to claim that "{value}" is not the missing verb in {q}.',
            f'It is not true that the blank in {q} does not contain "{value}".',
        )[(i // 2) % 4]
    else:
        raise ValueError(kind)
    return Item(f, stem + f" (According to 3GPP {f.standard} {f.spec})", options, label)


def verify_modal(item: Item, kind: str) -> None:
    f = item.fact
    if f.stem not in item.question or f.evidence != f.stem.replace("____", f.value):
        raise ValueError("Source mismatch")
    if kind == "choice":
        if (
            sorted(item.options.values()) != sorted(WORDS)
            or item.options.get(item.answer) != f.value
        ):
            raise ValueError("Invalid choice")
        return
    text = item.question.replace(f.stem, "")
    if kind == "force":
        match = {"may": "a permission", "should": "a recommendation"}.get(
            f.value, "a requirement"
        ) + "." in text
    else:
        words = re.findall(r'"(shall|must|may|should)"', text)
        neg = len(re.findall(r"\b(?:not|incorrect|false)\b", text))
        if len(words) != 1 or neg != {"single": 1, "double": 2}[kind]:
            raise ValueError("Invalid polarity")
        match = (words[0] == f.value) != (neg == 1)
    if item.answer != ("TRUE" if match else "FALSE"):
        raise ValueError("Wrong label")


def separate(rows: list[Fact], dev: set[str], old: set[Fact]) -> None:
    docs = {f.doc for f in old}
    keys = {f.key for f in old}
    texts = {f.evidence.casefold() for f in old}
    for f in rows:
        if f.doc in docs or f.key in keys or f.family in dev or f.evidence.casefold() in texts:
            raise ValueError("Repeated fact")
        docs.add(f.doc)
        keys.add(f.key)
        texts.add(f.evidence.casefold())


def exclusions(root: Path) -> tuple[set[str], set[Fact]]:
    _, dev, old = history(root)
    dev.update(OLD)
    for folder in (
        "p11set/practice",
        "p11set/blind",
        "p11denial",
        "p11multi",
        "p7pairs/close",
        "p10probes",
    ):
        for line in (root / folder / "provenance.jsonl").read_text().splitlines():
            raw = json.loads(line)
            raw.pop("ID")
            x = Fact(**raw)
            old.add(x)
            if folder != "p11set/blind":
                dev.add(x.family)
    for pair in json.loads((root / "p11multi/pairs.json").read_text()):
        for elem in pair:
            old.add(Fact(**elem["fact"]))
    return dev, old


def build(out: Path) -> None:
    dev, old = exclusions(out.parent)
    titles = {}
    db = next(Path("../data/db").glob("*fts.db"))
    pool = []
    rules = []
    known: dict[tuple[str, str], set[str]] = defaultdict(set)
    texts: dict[str, list[str]] = defaultdict(list)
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
                spec.split("-")[0] in dev
                or not match
                or spec != match[1] + "." + match[2] + (match[3] or "")
            ):
                continue
            texts[spec].append(text)
            for x in [*pool_text(doc, text, standard, spec), *glossary(doc, spec, standard, text)]:
                known[spec, x.fact.key].add(x.fact.value)
                pool.append(x)
            for line in re.split(r"(?<=\.) |\n", text):
                rule = parse_rule(line.strip())
                if rule:
                    f = rule.fact(doc, spec, standard)
                    known[spec, f.key].add(f.value)
                    rules.append(f)
    rng = Random(3112029)
    prior = {f.evidence.casefold() for f in old}
    valid = [
        x
        for x in pool
        if len(known[x.fact.spec, x.fact.key]) == 1 and x.fact.evidence.casefold() not in prior
    ]
    print("available", len(valid), len(rules), flush=True)
    general = allocate(valid.copy(), old, 200)
    valid_docs = {f.doc for f in old} | {row.fact.doc for row in general}
    used_keys = {f.key for f in old} | {row.fact.key for row in general}
    seen = set()
    rng.shuffle(valid)
    for position, item in enumerate(general):
        f = item.fact
        found = set()
        for body in texts[f.spec]:
            found.update(extract(f, body))
        if found != {f.value} or f.evidence.casefold() in seen:
            candidates = [
                x
                for x in valid
                if x.fact.kind == f.kind
                and x.fact.doc not in valid_docs
                and x.fact.key not in used_keys
                and x.fact.evidence.casefold() not in seen
            ]
            values = sorted({x.fact.value for x in candidates})
            for x in candidates:
                f = x.fact
                found = set()
                for body in texts[f.spec]:
                    found.update(extract(f, body))
                if found != {f.value}:
                    continue
                try:
                    replacement = create(x, values, item.answer, rng.randrange(4), rng)
                except ValueError:
                    continue
                verify(replacement)
                general[position] = replacement
                used_keys.add(f.key)
                valid_docs.add(f.doc)
                break
            else:
                raise ValueError("No replacement")
        seen.add(f.evidence.casefold())
    for item in general:
        verify(item)
    used = old | {i.fact for i in general}
    docs = {f.doc for f in used}
    keys = {f.key for f in used}
    families = Counter(i.fact.family for i in general)
    rng.shuffle(rules)
    items = [(i, i.fact.kind) for i in general]
    order = schedule()
    rng.shuffle(order)
    for idx, (kind, label, i) in enumerate(order):
        target = (
            "should",
            "may",
            "shall",
            "must",
            "shall",
            "may",
            "shall",
            "may",
            "should",
            "shall",
        )[idx % 10]
        choices = [
            f
            for f in rules
            if f.value == target
            and f.doc not in docs
            and f.key not in keys
            and len(known[f.spec, f.key]) == 1
            and f.evidence.casefold() not in prior
        ]
        f = min(choices, key=lambda v: families[v.family])
        families[f.family] += 1
        docs.add(f.doc)
        keys.add(f.key)
        task = modal_item(f, kind, label, i, rng)
        verify_modal(task, kind)
        items.append((task, kind))
    rng.shuffle(items)
    rows = [t.fact for t, _ in items]
    separate(rows, dev, old)
    for f, document in zip(rows, Documents(DATABASE).read([f.doc for f in rows]), strict=True):
        if not document or f.evidence not in document:
            raise ValueError("Evidence mismatch")
    summary = {
        "counts": Counter(k for _, k in items),
        "labels": Counter(t.answer for t, _ in items),
        "families": len(families),
        "peak": max(families.values()),
        "new_families": len(set(families) - {x.family for x in old}),
        "size": len(rows),
    }
    print(summary)
    export(out, [t for t, _ in items])
    (out / "strata.json").write_text(json.dumps([k for _, k in items]) + "\n")
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
