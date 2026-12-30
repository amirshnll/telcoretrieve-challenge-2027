import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass

from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.diagnose import Dataset
from telco.policy24 import MODES as PILOT
from telco.policy24 import Policy as Initial
from telco.reconcile import Snapshot
from telco.refine24 import MODES, Policy
from telco.reliability import Meter
from telco.run21 import replay
from telco.runner import DATA
from telco.trial21 import ROOT
from telco.trial23 import development, pair_counts
from telco.verify19 import hits


@dataclass(frozen=True)
class Score:
    mode: str
    original: int
    rewrite: int
    both: int
    total: int
    first: int
    second: int


def choose(trials: list[Score], pilot: bool = False) -> Score:
    modes = PILOT if pilot else MODES
    if len(trials) != len(modes) or {s.mode for s in trials} != set(modes):
        raise ValueError("Missing or repeated variant")
    for s in trials:
        if not (
            0 <= s.both <= min(s.original, s.rewrite)
            and s.original + s.rewrite - s.both <= 100
            and min(s.total, s.first, s.second) > 0
        ):
            raise ValueError("Inconsistent counts")
    return max(
        (s for s in trials if s.total < 9500),
        key=lambda s: (
            min(s.original, s.rewrite) > 92,
            s.both,
            min(s.original, s.rewrite),
            s.original + s.rewrite,
            max(s.first, s.second) < 9500,
            -s.first - s.second,
            -s.total,
            -modes.index(s.mode),
        ),
    )


def cost(pilot: bool) -> None:
    data = Dataset.load(DATA / "Test.csv")
    if len(data.questions) != 100 or data.labels:
        raise ValueError("Unexpected public input")
    ref = ROOT / "p23official"
    audit(data.source, ref)
    totals: Counter[str] = Counter()
    routes: Counter[str] = Counter()
    for q, x in zip(data.questions, Snapshot.load(ref), strict=True):
        if q.id != x.key:
            raise ValueError("Order mismatch")
        for mode in (PILOT if pilot else MODES):
            strategy = Initial(mode) if pilot else Policy(mode)
            _, prompt, route = strategy.decide(q, hits(x), 4096)
            totals[mode] += prompt.n_tokens
            routes[mode + "." + route] += 1
    print(totals, routes, flush=True)
    if min(totals.values()) >= 9500:
        raise ValueError("No feasible cost")
    with (ROOT / "p24cost.json").open("x") as out:
        json.dump({"cost": totals, "routes": routes}, out, indent=2)


def run(key: str, pilot: bool) -> None:
    data = development(key)
    if len(data.labels) != 100:
        raise ValueError("Incomplete development input")
    search = replay(data, "p23" + key + "align")
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for mode in (PILOT if pilot else MODES):
        folder = ROOT / ("p24" + key + mode)
        strategy = Initial(mode) if pilot else Policy(mode)
        strategy.run(data.source, folder, search, model)


def select(pilot: bool) -> None:
    costs = json.loads((ROOT / "p24cost.json").read_text())["cost"]
    trials = []
    for mode in (PILOT if pilot else MODES):
        outcomes = []
        refs = []
        totals = []
        for key in ("dev", "practice"):
            data = development(key)
            folder = ROOT / ("p24" + key + mode)
            totals.append(int(audit(data.source, folder)["tokens"]))
            refs.append([(q.options, data.labels[q.id]) for q in data.questions])
            outcomes.append([x.answer == data.labels[x.key] for x in Snapshot.load(folder)])
        if refs[0] != refs[1]:
            raise ValueError("Unpaired development questions")
        a, b, both = pair_counts(*outcomes)
        trials.append(Score(mode, a, b, both, costs[mode], totals[0], totals[1]))
    best = choose(trials, pilot)
    print(trials, best)
    with (ROOT / "p24choice.json").open("x") as out:
        json.dump({"trials": [asdict(x) for x in trials], "mode": best.mode}, out, indent=2)


def locked() -> Policy:
    obj = json.loads((ROOT / "p24choice.json").read_text())
    best = choose([Score(**x) for x in obj["trials"]])
    if obj["mode"] != best.mode:
        raise ValueError("Policy drift")
    return Policy(best.mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=["dev", "practice", "cost", "select"])
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    key = args.key
    if key == "cost":
        cost(args.pilot)
    elif key == "select":
        select(args.pilot)
    else:
        run(key, args.pilot)
