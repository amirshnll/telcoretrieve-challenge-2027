import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from open_telco_rag.challenge.seed import set_all_seeds

from telco.adaptive24 import locked as phase24
from telco.audit15 import rows
from telco.bank12 import separate
from telco.bank22 import select, verify
from telco.bank23 import available
from telco.bank24 import KEYS, paired
from telco.blend22 import selected
from telco.candidate19 import Candidate
from telco.diagnose import Dataset
from telco.evidence22 import Search22
from telco.language14 import parse, profile
from telco.reliability import Meter
from telco.run21 import replay
from telco.runner import DATA
from telco.runner15 import Run
from telco.source22 import BANKS, ROOT, prior
from telco.support20 import Support
from telco.synthesis import Fact, export
from telco.trial21 import locked as phase21
from telco.trial23 import locked as phase23
from telco.verify20 import Origin

SEED = 250317


def candidates(pool: list[Fact], old: set[Fact], dev: set[str]) -> list[Fact]:
    meanings: dict[tuple[str, str], set[str]] = defaultdict(set)
    for f in pool:
        meanings[f.spec, f.key].add(f.value)
    return [f for f in available(pool, old, dev) if len(meanings[f.spec, f.key]) == 1]


def unseen(facts: list[Fact], old: set[Fact]) -> list[bool]:
    previous = {f.family for f in old}
    return [f.family not in previous for f in facts]


def build() -> None:
    dev, old = prior()
    banks = ("p22bank/dev", "p22bank/blind", "p22logicbank", "p23bank/fresh", "p24bank/original")
    for bank in banks:
        group = rows(ROOT / bank)
        old.update(x.fact for x in group)
        if bank in ("p22bank/dev", "p24bank/original"):
            dev.update(x.fact.family for x in group)
    more = (
        "p21bank/rewrite", "p20bank/stress", "p23bank/alternate", "p24bank/rewrite",
        "../data/Test.csv",
    )
    blocked = {
        parse(q.question).stem.casefold()
        for name in (*BANKS, *banks, *more)
        for q in Dataset.load(ROOT / name).questions
    }
    pool = [Fact(**json.loads(s)) for s in (ROOT / "p22pool.jsonl").read_text().splitlines()]
    rng = Random(SEED)
    sample = select(candidates(pool, old, dev), 2, rng, blocked)
    rng.shuffle(sample)
    separate([x.fact for x in sample], dev, old)
    verify(sample)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        folder = Path(tmp) / "p25bank"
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
                kinds=Counter(x.fact.kind for x in items),
            )
            print(key, info, flush=True)
            (path / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        folder.rename(ROOT / "p25bank")


def paths(key: str) -> tuple[Run, Run]:
    if key not in KEYS:
        raise ValueError("Invalid panel")
    prefix = "p25" + key
    first = Run("p25bank/" + key, "", prefix + "18a", "align")
    return first, Run(first.bank, first.name, prefix + "20c", "26")


def control(key: str) -> None:
    a, b = paths(key)
    set_all_seeds(1234)
    data = Dataset.load(ROOT / a.bank)
    model = Meter.load(DATA / "gemma", "cuda:0")
    Candidate(ROOT, Origin(a.mode)).evaluate(a, model)
    Candidate(ROOT, Support(b.mode)).evaluate(b, model)
    search = replay(data, a.name)
    prefix = "p25" + key
    phase21().run(data.source, ROOT / (prefix + "21"), search, model)
    selected().run(data.source, ROOT / (prefix + "22"), Search22(search), model)
    phase23().run(data.source, ROOT / (prefix + "23"), Search22(search), model)
    phase24().run(data.source, ROOT / (prefix + "24"), replay(data, prefix + "23"), model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=["build", *KEYS])
    key = parser.parse_args().key
    if key == "build":
        build()
    else:
        control(key)
