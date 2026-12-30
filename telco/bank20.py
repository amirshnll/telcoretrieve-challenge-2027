import json
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from telco.audit15 import rows
from telco.audit17 import check_balance, extras
from telco.bank12 import separate
from telco.bank18 import history, verify_corpus
from telco.bank19 import TOPICS, check_mix, reword, rotate
from telco.diagnose import Dataset
from telco.fields18 import Expanded, ExpandedBank
from telco.language14 import parse, profile
from telco.language17 import suffix
from telco.synthesis import Item, export
from telco.transfer19 import frequent

SEED = 200417
PREVIOUS = ("p18blind", "p18confirm/p18blind", "p19/p18blind", "p19transfer")
OPPOSITE = {"TRUE": "FALSE", "FALSE": "TRUE"}


def disjoint(entries: list[str], blocked: set[str], n: int) -> None:
    if len(entries) != n or len(set(entries)) != n or set(entries) & blocked:
        raise ValueError("Overlapping samples")


def check_pair(left: Item, right: Item) -> None:
    if left.fact != right.fact or left.answer == right.answer:
        raise ValueError("Different source or unchanged target")
    if left.options:
        if (
            left.question != right.question
            or set(left.options) != set(right.options)
            or sorted(left.options.values()) != sorted(right.options.values())
            or left.options[left.answer] != right.options[right.answer]
            or any(v == right.options[k] for k, v in left.options.items())
        ):
            raise ValueError("Unmatched options")
    elif (
        right.options
        or right.answer != OPPOSITE.get(left.answer)
        or left.question not in right.question
    ):
        raise ValueError("Invalid polarity")


def perturb(x: Item, i: int) -> Item:
    if x.options:
        other = rotate(x, 1 + i % (len(x.options) - 1))
    else:
        if not x.question.endswith(suffix(x.fact)) or x.answer not in OPPOSITE:
            raise ValueError("Missing assertion")
        start = ("It is not the case that ", "It is not true that ")[i % 2]
        other = replace(x, question=start + x.question, answer=OPPOSITE[x.answer])
    check_pair(x, other)
    return other


def build(root: Path) -> None:
    dev, old = history(root)
    for name in PREVIOUS:
        old.update(x.fact for x in rows(root / name))
        if (root / name / "extras.json").exists():
            old.update(x for x in extras(root / name) if x)
    db = Expanded(old, dev)
    db.scan()
    bank = ExpandedBank(db)
    bank.rng = Random(SEED)
    prior = bank.counts
    bank.counts = frequent(prior)
    bank.fresh()
    bank.counts = prior
    for i, k in enumerate(TOPICS[:-1]):
        bank.singles(k, i)
        print(k, len(bank.cases), flush=True)
    bank.rng.shuffle(bank.cases)
    first = []
    for i, c in enumerate(bank.cases):
        reword(c, i)
        first.append(c.a)
    second = [perturb(item, i) for i, item in enumerate(first)]
    facts = [x.fact for x in first]
    separate(facts, dev, old)
    check_mix([f.kind for f in facts])
    verify_corpus(facts)
    blocked = {
        parse(q.question).stem.casefold()
        for name in (
            *PREVIOUS,
            "p17blind",
            "p17rewrite",
            "p18rewrite",
            "p18confirm/p18rewrite",
            "p19/p18rewrite",
            "../data/Test.csv",
        )
        for q in Dataset.load(root / name).questions
    }
    with TemporaryDirectory(dir=root.parent) as tmp:
        target = Path(tmp) / "p20bank"
        target.mkdir()
        for key, items in (("primary", first), ("stress", second)):
            disjoint([parse(x.question).stem.casefold() for x in items], blocked, 200)
            check_balance(
                [len(x.options) for x in items], [x.answer for x in items if not x.options]
            )
            path = target / key
            export(path, items)
            if rows(path) != items:
                raise ValueError("Invalid export")
            info = profile(Dataset.load(path).questions)
            info.update(
                families=len({f.family for f in facts}),
                new_families=len({f.family for f in facts if not prior[f.family]}),
                prior=len(old),
                seed=SEED,
            )
            (path / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
            print(key, info)
        target.rename(root / "p20bank")


if __name__ == "__main__":
    build(Path("../runs"))
