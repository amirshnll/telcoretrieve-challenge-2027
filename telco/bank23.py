import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from telco.audit15 import rows
from telco.bank12 import separate
from telco.bank22 import select, verify
from telco.bound22 import eligible
from telco.diagnose import Dataset
from telco.language14 import parse, profile
from telco.language17 import suffix
from telco.source22 import BANKS, ROOT, prior
from telco.style22 import rephrase
from telco.synthesis import Fact, Item, export

SEED = 230415


def available(pool: list[Fact], old: set[Fact], dev: set[str]) -> list[Fact]:
    docs = {x.doc for x in old}
    keys = {x.key for x in old}
    lines = {x.evidence.casefold() for x in old}
    return [
        f
        for f in pool
        if f.doc not in docs
        and f.family not in dev
        and f.key not in keys
        and f.evidence.casefold() not in lines
        and eligible(f.kind, f.value)
    ]


def variant(item: Item) -> Item:
    from open_telco_rag.challenge.questions import ChallengeQuestion

    if not item.question.endswith(suffix(item.fact)):
        raise ValueError("Invalid source")
    q = ChallengeQuestion("variant", item.question, item.options)
    stem = rephrase(q).question
    if not stem.endswith(suffix(item.fact)) or re.findall(r"\d+", stem) != re.findall(
        r"\d+", q.question
    ):
        raise ValueError("Unstable reference")
    return replace(item, question=stem)


def build() -> None:
    dev, old = prior()
    names = ("p22bank/dev", "p22bank/blind", "p22logicbank")
    for name in names:
        batch = rows(ROOT / name)
        old.update(x.fact for x in batch)
        if name == names[0]:
            dev.update(x.fact.family for x in batch)
    pool = [Fact(**json.loads(s)) for s in (ROOT / "p22pool.jsonl").read_text().splitlines()]
    blocked = {
        parse(q.question).stem.casefold()
        for name in (*BANKS, *names, "p21bank/rewrite", "p20bank/stress", "../data/Test.csv")
        for q in Dataset.load(ROOT / name).questions
    }
    rng = Random(SEED)
    sample = select(available(pool, old, dev), 2, rng, blocked)
    rng.shuffle(sample)
    separate([x.fact for x in sample], dev, old)
    verify(sample)
    panels = {
        "practice": [variant(x) for x in rows(ROOT / names[0])],
        "fresh": sample,
        "alternate": [variant(x) for x in sample],
    }
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        folder = Path(tmp) / "p23bank"
        folder.mkdir()
        for key, items in panels.items():
            if len({x.question for x in items}) != len(items):
                raise ValueError("Nonunique panel")
            if key == "alternate" and any(
                parse(x.question).stem.casefold() in blocked for x in items
            ):
                raise ValueError("Reused stem")
            path = folder / key
            export(path, items)
            if rows(path) != items:
                raise ValueError("Export drift")
            info = profile(Dataset.load(path).questions)
            info.update(
                families=len({x.fact.family for x in items}),
                seed=SEED,
                kinds=Counter(x.fact.kind for x in items),
            )
            print(key, info, flush=True)
            (path / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        folder.rename(ROOT / "p23bank")


if __name__ == "__main__":
    build()
