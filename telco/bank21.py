import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from telco.audit15 import rows
from telco.audit17 import check_balance, extras
from telco.bank12 import separate
from telco.bank18 import history, verify_corpus
from telco.bank19 import reword
from telco.bank20 import PREVIOUS, disjoint
from telco.diagnose import Dataset
from telco.fields18 import Expanded, ExpandedBank
from telco.language14 import parse, profile
from telco.synthesis import export
from telco.transfer19 import frequent

SEED = 210173
KINDS = ("field", "actor", "definition", "field")


def check_transfer(kinds: list[str], sizes: list[int], truth: list[str]) -> None:
    if Counter(kinds) != Counter(["reference", *KINDS] * 40):
        raise ValueError("Unexpected transfer sample")
    check_balance(sizes, truth)


def build(root: Path) -> None:
    dev, old = history(root)
    previous = (*PREVIOUS, "p20bank/primary", "p20confirm")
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
    for i, kind in enumerate(KINDS):
        bank.singles(kind, i)
        print(kind, len(bank.cases), flush=True)
    bank.rng.shuffle(bank.cases)
    cases = [reword(case, i) for i, case in enumerate(bank.cases)]
    facts = [case.a.fact for case in cases]
    separate(facts, dev, old)
    fields = [f for f in facts if f.kind == "field"]
    if len(fields) != 80:
        raise ValueError("Unexpected table count")
    verify_corpus([f for f in facts if f.kind != "field"] + fields[:40])
    verify_corpus(fields[40:])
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
    with TemporaryDirectory(dir=root.parent) as tmp:
        target = Path(tmp) / "p21bank"
        target.mkdir()
        for key in ("transfer", "rewrite"):
            items = [
                c.a if key == "transfer" else replace(c.a, question=c.b.question) for c in cases
            ]
            stems = [parse(x.question).stem.casefold() for x in items]
            disjoint(stems, blocked, 200)
            blocked.update(stems)
            check_transfer(
                [x.fact.kind for x in items],
                [len(x.options) for x in items],
                [x.answer for x in items if not x.options],
            )
            path = target / key
            export(path, items)
            if rows(path) != items:
                raise ValueError("Export drift")
            info = profile(Dataset.load(path).questions)
            info.update(
                families=len({f.family for f in facts}),
                seed=SEED,
                prior=len(old),
                new_families=len({f.family for f in facts if not prior[f.family]}),
            )
            (path / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
            print(key, info)
        target.rename(root / "p21bank")


if __name__ == "__main__":
    build(Path("../runs"))
