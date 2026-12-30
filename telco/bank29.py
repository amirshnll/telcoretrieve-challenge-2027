import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from open_telco_rag.challenge.seed import set_all_seeds

from telco.adaptive24 import locked as phase24
from telco.audit15 import rows
from telco.bank12 import separate
from telco.bank22 import select, verify
from telco.bank24 import KEYS, paired
from telco.bank25 import unseen
from telco.bank28 import BANKS_TO_SKIP as OLD
from telco.bank28 import eligible as previous
from telco.blend22 import selected
from telco.candidate19 import Candidate
from telco.diagnose import Dataset
from telco.evidence22 import Search22
from telco.fusion27 import Fusion
from telco.language14 import parse, profile
from telco.refit28 import locked as phase28s
from telco.reliability import Meter
from telco.run21 import replay
from telco.runner import DATA
from telco.runner15 import Run
from telco.search26 import Engine, Search
from telco.source22 import BANKS, ROOT, prior
from telco.support20 import Support
from telco.synthesis import Fact, export
from telco.trial21 import locked as phase21
from telco.trial23 import locked as phase23
from telco.trial25 import locked as phase25
from telco.trial26 import locked as selected26
from telco.trial27 import locked as phase27
from telco.trial28 import locked as phase28
from telco.verify20 import Origin

SEED = 290317


def eligible(pool: list[Fact], old: set[Fact], dev: set[str]) -> list[Fact]:
    return [
        f
        for f in previous(pool, old, dev)
        if f.evidence.strip() and (f.kind != "number" or f.stem.count("@") == 1)
    ]


BANKS_TO_SKIP = (*OLD, "p28bank/original")


def build() -> None:
    dev, old = prior()
    banks = BANKS_TO_SKIP
    for bank in banks:
        group = rows(ROOT / bank)
        old.update(x.fact for x in group)
        if bank == "p22bank/dev":
            dev.update(x.fact.family for x in group)
    more = (
        "p21bank/rewrite",
        "p20bank/stress",
        "p23bank/alternate",
        "p24bank/rewrite",
        "p25bank/rewrite",
        "p26bank/rewrite",
        "p27bank/rewrite",
        "p28bank/rewrite",
        "p23bank/practice",
        "../data/Test.csv",
    )
    blocked = {
        parse(q.question).stem.casefold()
        for name in (*BANKS, *banks, *more)
        for q in Dataset.load(ROOT / name).questions
    }
    pool = [Fact(**json.loads(s)) for s in (ROOT / "p22pool.jsonl").read_text().splitlines()]
    recent = {x.fact.family for x in rows(ROOT / "p28bank/original")}
    rng = Random(SEED)
    sample = select(eligible(pool, old, dev), 2, rng, blocked)
    rng.shuffle(sample)
    separate([x.fact for x in sample], dev, old)
    verify(sample)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        folder = Path(tmp) / "p29bank"
        folder.mkdir()
        cold = unseen([x.fact for x in sample], old)
        (folder / "unseen.json").write_text(json.dumps(cold) + "\n")
        for key, items in zip(KEYS, (sample, paired(sample, blocked)), strict=True):
            path = folder / key
            export(path, items)
            if rows(path) != items or len(items) != 200:
                raise ValueError("Invalid sample")
            info = profile(Dataset.load(path).questions)
            info.update(
                families=len({x.fact.family for x in items}),
                seed=SEED,
                unseen=sum(cold),
                outside_28=sum(x.fact.family not in recent for x in items),
                kinds=Counter(x.fact.kind for x in items),
            )
            print(key, info, flush=True)
            (path / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        folder.rename(ROOT / "p29bank")


def paths(key: str) -> tuple[Run, Run]:
    if key not in KEYS:
        raise ValueError("Invalid panel")
    prefix = "p29" + key
    first = Run("p29bank/" + key, "", prefix + "18a", "align")
    return first, Run(first.bank, first.name, prefix + "20c", "26")


def control(key: str) -> None:
    a, b = paths(key)
    set_all_seeds(1234)
    data = Dataset.load(ROOT / a.bank)
    model = Meter.load(DATA / "gemma", "cuda:0")
    Candidate(ROOT, Origin(a.mode)).evaluate(a, model)
    Candidate(ROOT, Support(b.mode)).evaluate(b, model)
    search = replay(data, a.name)
    prefix = "p29" + key
    phase21().run(data.source, ROOT / (prefix + "21"), search, model)
    selected().run(data.source, ROOT / (prefix + "22"), Search22(search), model)
    phase23().run(data.source, ROOT / (prefix + "23"), Search22(search), model)
    for label, strategy in (("24", phase24()), ("25", phase25())):
        strategy.run(data.source, ROOT / (prefix + label), replay(data, prefix + "23"), model)

    path = ROOT / (prefix + "26")
    phase25().run(
        data.source, path, Search(Engine(), selected26(), path.with_suffix(".search.jsonl")), model
    )

    parent = Fusion(replay(data, prefix + "25"), replay(data, prefix + "26"))
    phase27().run(data.source, ROOT / (prefix + "27"), parent, model)
    for label, policy in (("28", phase28()), ("28s", phase28s())):
        policy.run(data.source, ROOT / (prefix + label), replay(data, prefix + "27"), model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=["build", *KEYS])
    key = parser.parse_args().key
    if key == "build":
        build()
    else:
        control(key)
