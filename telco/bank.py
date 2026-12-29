import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from random import Random
from typing import TextIO

from open_telco_rag.challenge.seed import set_all_seeds

from telco.generation import Generator, LabelGemma
from telco.monitor import Monitor
from telco.synthesis import (
    KINDS,
    Fact,
    Item,
    Partition,
    Registry,
    allocate,
    compose,
    export,
    extract,
)

Selection = tuple[Fact, str, list[str]]


class Bank:
    def __init__(self) -> None:
        self.facts: dict[str, list[Fact]] = defaultdict(list)
        self.values: dict[str, set[str]] = defaultdict(set)
        self.keys: dict[tuple[str, str], set[str]] = defaultdict(set)

    def add(self, fact: Fact) -> None:
        self.facts[fact.kind].append(fact)
        self.values[fact.kind].add(fact.value)
        self.keys[fact.spec, fact.key].add(fact.value.lower())

    def choices(self, fact: Fact, rng: Random) -> list[str]:
        pool = sorted(self.values[fact.kind])
        rng.shuffle(pool)
        options: list[str] = []
        for value in pool:
            if value.lower() in fact.evidence.lower() or fact.value.lower() in value.lower():
                continue
            if fact.kind == "quantity" and value.split()[1] != fact.value.split()[1]:
                continue
            if fact.kind == "definition" and abs(len(value.split()) - len(fact.value.split())) > 1:
                continue
            if fact.kind == "field" and abs(len(value) - len(fact.value)) > 8:
                continue
            if value.lower() not in {x.lower() for x in options}:
                options.append(value)
            if len(options) == 6:
                break
        return options

    def select(
        self, plan: list[tuple[str, str]], registry: Registry, rng: Random
    ) -> list[Selection]:
        for pool in self.facts.values():
            rng.shuffle(pool)
        counts: Counter[str] = Counter()
        selected: list[Selection] = []
        for kind, label in plan:
            pool = self.facts[kind]
            pool.sort(key=lambda f: -counts[f.family])
            while pool:
                fact = pool.pop()
                if len(self.keys[fact.spec, fact.key]) != 1 or counts[fact.family] >= 10:
                    continue
                choices = self.choices(fact, rng)
                if len(choices) < 3 or not registry.accept(fact):
                    continue
                selected.append((fact, label, choices))
                counts[fact.family] += 1
                break
            else:
                raise ValueError(f"No valid {kind} candidate after {len(selected)} items")
        return selected


def author(
    fact: Fact, label: str, choices: list[str], rng: Random, model: Generator, log: TextIO
) -> Item:
    if label == "TRUE":
        return compose(fact, label, [], rng)
    keys = tuple("ABCDEF"[: len(choices)])
    pool = "\n".join(f"{letter}. {text}" for letter, text in zip(keys, choices, strict=True))
    prompt = (
        f"Write a telecom quiz distractor. Source: {fact.evidence}\nCorrect term:"
        f" {fact.value}\nWhich alternative is most plausible but inconsistent with that exact"
        f" source? Reply with one letter.\n{pool}"
    )
    rendered = model.render(prompt)
    result = model.generate(rendered, keys)
    print(
        json.dumps(
            {"doc": fact.doc, "input_prompt": prompt, "rendered": rendered, "choice": result}
        ),
        file=log,
        flush=True,
    )
    order = [
        choices[keys.index(result)],
        *(v for k, v in zip(keys, choices, strict=True) if k != result),
    ]
    return compose(fact, label, order, rng)


def statement_matches(item: Item) -> bool:
    return item.question == compose(item.fact, "TRUE", [], Random(0)).question


def validate(items: list[Item], name: str, size: int) -> None:
    if (
        len(items) != size
        or len({i.question for i in items}) != size
        or len({i.fact.doc for i in items}) != size
    ):
        raise ValueError("Invalid size or duplicates")
    counts = Counter(i.answer for i in items)
    if (
        counts["TRUE"] != size // 4
        or counts["FALSE"] != size // 4
        or any(sum(i.fact.kind == kind for i in items) != size // 4 for kind in KINDS)
    ):
        raise ValueError("Unbalanced dataset")
    for item in items:
        f = item.fact
        if Partition.of(f.spec) != name or f not in extract(f.doc, f.evidence, f.standard):
            raise ValueError("Unverified provenance")
        if item.options:
            if len(set(item.options.values())) != 4 or item.options[item.answer] != f.value:
                raise ValueError("Invalid option key")
        elif statement_matches(item) != (item.answer == "TRUE"):
            raise ValueError("Invalid statement")


def generate(db: Path, output: Path) -> None:
    output.mkdir()
    set_all_seeds(1234)
    registry = Registry()
    banks = {"dev": Bank(), "holdout": Bank()}
    with (
        Monitor(output),
        closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn,
    ):
        titles: dict[str, str] = {}
        for doc, text in conn.execute("SELECT doc_id,text FROM bm25_index ORDER BY rowid"):
            filename = doc.split("::")[0]
            if doc.endswith("::0"):
                match = re.search(r"3GPP (TS|TR) (\d{2}\.\d{3}(?:-\d+)?)\b", text[:120])
                if match:
                    titles[filename] = match[1] + " " + match[2]
            if filename not in titles:
                continue
            standard, number = titles[filename].split()
            for fact in extract(doc, text, standard):
                if fact.spec != number:
                    continue
                name = Partition.of(fact.spec)
                if name:
                    banks[name].add(fact)
        summary: dict[str, object] = {}
        selections: dict[str, list[Selection]] = {}
        for name, size in (("dev", 300), ("holdout", 200)):
            rng = Random(1234)
            bank = banks[name]
            print(name, {k: len(v) for k, v in bank.facts.items()}, flush=True)
            selections[name] = bank.select(allocate(size, rng), registry, rng)
        model = LabelGemma.load(db.parent.parent / "gemma", "cuda:1")
        for name, rows in selections.items():
            items: list[Item] = []
            rng = Random(2027)
            with (output / f"{name}_author.jsonl").open("x") as log:
                for fact, label, choices in rows:
                    items.append(author(fact, label, choices, rng, model, log))
                    if len(items) % 25 == 0:
                        print(name, len(items), flush=True)
            validate(items, name, len(rows))
            folder = output / name
            export(folder, items)
            summary[name] = {
                "size": len(items),
                "families": len({i.fact.family for i in items}),
                "labels": dict(Counter(i.answer for i in items)),
                "kinds": dict(Counter(i.fact.kind for i in items)),
                "sha256": {
                    f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(folder.iterdir())
                },
            }
        (output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(next(Path("../data/db").glob("*fts.db")), args.output)
