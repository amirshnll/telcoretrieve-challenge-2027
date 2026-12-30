import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass

from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.diagnose import Dataset
from telco.evidence22 import Search22
from telco.policy23 import MODES, Policy
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.run21 import replay
from telco.runner import DATA
from telco.trial21 import ROOT
from telco.verify19 import hits


@dataclass(frozen=True)
class Score:
    mode: str
    original: int
    rewrite: int
    both: int
    total: int


def choose(trials: list[Score]) -> Score:
    if len(trials) != len(MODES) or {s.mode for s in trials} != set(MODES):
        raise ValueError("Missing or repeated variant")
    for s in trials:
        if not (
            0 <= s.both <= min(s.original, s.rewrite)
            and s.original + s.rewrite - s.both <= 100
            and s.total > 0
        ):
            raise ValueError("Inconsistent counts")
    return max(
        (s for s in trials if s.total < 10000),
        key=lambda s: (
            s.both,
            min(s.original, s.rewrite),
            s.original + s.rewrite,
            -s.total,
            -MODES.index(s.mode),
        ),
    )


def pair_counts(a: list[bool], b: list[bool]) -> tuple[int, int, int]:
    return sum(a), sum(b), sum(i and j for i, j in zip(a, b, strict=True))


def cost() -> None:
    data = Dataset.load(DATA / "Test.csv")
    if len(data.questions) != 100 or data.labels:
        raise ValueError("Unexpected public input")
    ref = ROOT / "p22official"
    audit(data.source, ref)
    totals: Counter[str] = Counter()
    routes: Counter[str] = Counter()
    for q, x in zip(data.questions, Snapshot.load(ref), strict=True):
        if q.id != x.key:
            raise ValueError("Order mismatch")
        for mode in MODES:
            _, prompt, route = Policy(mode).decide(q, hits(x), 4096)
            totals[mode] += prompt.n_tokens
            routes[mode + "." + route] += 1
    print(totals, routes, flush=True)
    if min(totals.values()) >= 10000:
        raise ValueError("No feasible cost")
    with (ROOT / "p23cost.json").open("x") as out:
        json.dump({"cost": totals, "routes": routes}, out, indent=2)


def development(key: str) -> Dataset:
    return Dataset.load(ROOT / ("p22bank/dev" if key == "dev" else "p23bank/practice"))


def run(key: str) -> None:
    data = development(key)
    base = development("dev")
    if len(base.labels) != 100 or len(data.labels) != 100:
        raise ValueError("Incomplete practice panel")
    engine = replay(base, "p22dev18a")
    engine.ids = {
        r.question: engine.ids[q.question]
        for q, r in zip(base.questions, data.questions, strict=True)
    }
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for mode in MODES:
        folder = ROOT / ("p23" + key + mode)
        Policy(mode).run(data.source, folder, Search22(engine), model)


def select() -> None:
    costs = json.loads((ROOT / "p23cost.json").read_text())["cost"]
    trials = []
    for mode in MODES:
        outcomes = []
        refs = []
        for key in ("dev", "practice"):
            data = development(key)
            folder = ROOT / ("p23" + key + mode)
            audit(data.source, folder)
            snapshots = Snapshot.load(folder)
            refs.append([(q.options, data.labels[q.id]) for q in data.questions])
            outcomes.append([x.answer == data.labels[x.key] for x in snapshots])
        if refs[0] != refs[1]:
            raise ValueError("Unpaired development questions")
        trials.append(Score(mode, *pair_counts(*outcomes), costs[mode]))
    best = choose(trials)
    print(trials, best)
    with (ROOT / "p23choice.json").open("x") as out:
        json.dump({"trials": [asdict(x) for x in trials], "mode": best.mode}, out, indent=2)


def locked() -> Policy:
    obj = json.loads((ROOT / "p23choice.json").read_text())
    best = choose([Score(**x) for x in obj["trials"]])
    if obj["mode"] != best.mode:
        raise ValueError("Policy drift")
    return Policy(best.mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=["dev", "practice", "cost", "select"])
    key = parser.parse_args().key
    if key == "cost":
        cost()
    elif key == "select":
        select()
    else:
        run(key)
