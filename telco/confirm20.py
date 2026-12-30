import json
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from telco.audit15 import rows
from telco.audit17 import check_balance, extras
from telco.bank12 import separate
from telco.bank18 import history, verify_corpus
from telco.bank19 import TOPICS, check_mix, reword
from telco.bank20 import OPPOSITE, PREVIOUS, check_pair, disjoint
from telco.diagnose import Dataset
from telco.fields18 import Expanded, ExpandedBank
from telco.language14 import parse, profile
from telco.language17 import suffix
from telco.synthesis import Item, export
from telco.transfer19 import frequent

SEED = 200507


def change(t: Item, i: int) -> Item:
    if t.options or t.answer not in OPPOSITE or not t.question.endswith(suffix(t.fact)):
        raise ValueError("Invalid assertion")
    start = ("It is false that ", "It is incorrect to say that ")[i % 2]
    x = replace(t, question=start + t.question, answer=OPPOSITE[t.answer])
    check_pair(t, x)
    return x


def select_negated(items: list[Item]) -> set[int]:
    rng = Random(SEED)
    mask = set()
    for topic in TOPICS:
        for answer in OPPOSITE:
            eligible = [
                i
                for i, t in enumerate(items)
                if t.fact.kind == topic and t.answer == answer and not t.options
            ]
            if len(eligible) != 10:
                raise ValueError("Class imbalance")
            mask.update(rng.sample(eligible, 5))
    return mask


def build(root: Path) -> None:
    dev, old = history(root)
    previous = (*PREVIOUS, "p20bank/primary")
    for name in previous:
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
    base = []
    for i, c in enumerate(bank.cases):
        reword(c, i)
        base.append(c.b)
    mask = select_negated(base)
    items = [change(x, i) if i in mask else x for i, x in enumerate(base)]
    facts = [x.fact for x in items]
    separate(facts, dev, old)
    check_mix([f.kind for f in facts])
    verify_corpus(facts)
    blocked = {
        parse(q.question).stem.casefold()
        for name in (
            *previous,
            "p20bank/stress",
            "p17blind",
            "p17rewrite",
            "p18rewrite",
            "p18confirm/p18rewrite",
            "p19/p18rewrite",
            "../data/Test.csv",
        )
        for q in Dataset.load(root / name).questions
    }
    disjoint([parse(x.question).stem.casefold() for x in base], blocked, 200)
    disjoint([parse(x.question).stem.casefold() for x in items], blocked, 200)
    check_balance([len(x.options) for x in items], [x.answer for x in items if not x.options])
    with TemporaryDirectory(dir=root.parent) as tmp:
        path = Path(tmp) / "p20confirm"
        export(path, items)
        if rows(path) != items:
            raise ValueError("Invalid export")
        info = profile(Dataset.load(path).questions)
        info.update(
            families=len({f.family for f in facts}),
            new_families=len({f.family for f in facts if not prior[f.family]}),
            prior=len(old),
            seed=SEED,
            negated=len(mask),
        )
        (path / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        (path / "mask.json").write_text(json.dumps(sorted(mask)) + "\n")
        print(info)
        path.rename(root / "p20confirm")


if __name__ == "__main__":
    build(Path("../runs"))
