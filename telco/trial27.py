import argparse
import json
from collections import Counter
from dataclasses import asdict

from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.capture27 import KEYS, captured
from telco.diagnose import Dataset
from telco.fusion27 import combine
from telco.policy27 import MODES, Policy
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.runner import DATA
from telco.trial21 import ROOT
from telco.trial23 import development
from telco.trial25 import Counts, Score, measure
from telco.trial25 import locked as parent
from telco.trial26 import locked as retrieval
from telco.verify19 import hits


def choose(scores: list[Score]) -> Score:
    if tuple(s.mode for s in scores) != MODES:
        raise ValueError("Incomplete trial")
    base = scores[0]
    for s in scores:
        if not s.mc.valid() or not s.tf.valid() or min(s.first, s.second, s.public) < 1:
            raise ValueError("Invalid trial")

    def rank(s: Score) -> tuple[int, ...]:
        a, b = s.mc.first + s.tf.first, s.mc.second + s.tf.second
        return (
            int(s.public < 10000),
            s.mc.both + s.tf.both,
            min(a, b),
            min(s.tf.first, s.tf.second),
            a + b,
            -s.public,
            -s.first - s.second,
        )

    return max((s for s in scores if s.mc.retains(base.mc) and s.tf.retains(base.tf)), key=rank)


def cost() -> None:
    data = Dataset.load(DATA / "Test.csv")
    if len(data.questions) != 100 or data.labels:
        raise ValueError("Invalid public data")
    left, right = ROOT / "p25official", ROOT / "p26official"
    for folder in (left, right):
        audit(data.source, folder)
    totals: Counter[str] = Counter()
    routes: Counter[str] = Counter()
    for q, a, b in zip(data.questions, Snapshot.load(left), Snapshot.load(right), strict=True):
        if q.id != a.key or q.id != b.key:
            raise ValueError("Mismatched ID")
        choice = combine(q.question, hits(a), hits(b))
        routes[choice.reason] += 1
        for mode in MODES:
            _, prompt, route = Policy(mode).decide(q, choice.hits, 4096)
            totals[mode] += prompt.n_tokens
            routes[mode + "." + route] += 1
    print(totals, routes)
    with (ROOT / "p27cost.json").open("x") as out:
        print(json.dumps({"cost": totals, "routes": routes}, indent=2), file=out)


def run(key: str) -> None:
    data = development(key)
    search = captured(key)
    cached = {q.question: search(q.question) for q in data.questions}
    model = Meter.load(DATA / "gemma", "cuda:0")
    for mode in MODES:
        print(mode, flush=True)
        Policy(mode).run(data.source, ROOT / ("p27" + key + mode), cached.__getitem__, model)


def score(mode: str, public: int) -> Score:
    mc: list[list[bool]] = []
    tf: list[list[bool]] = []
    refs = []
    costs = []
    for key in KEYS:
        data = development(key)
        path = ROOT / ("p27" + key + mode)
        costs.append(int(audit(data.source, path)["tokens"]))
        refs.append([(q.options, data.labels[q.id]) for q in data.questions])
        mc.append([])
        tf.append([])
        base = Snapshot.load(ROOT / ("p27" + key + "fusion"))
        for q, x, y in zip(data.questions, base, Snapshot.load(path), strict=True):
            if x.ids != y.ids or x.texts != y.texts or x.key != q.id or y.key != q.id:
                raise ValueError("Different development evidence")
            (mc if q.options else tf)[-1].append(y.answer == data.labels[q.id])
    if refs[0] != refs[1]:
        raise ValueError("Unpaired development data")
    return Score(mode, measure(*mc), measure(*tf), public, *costs)


def select() -> None:
    info = json.loads((ROOT / "p27cost.json").read_text())
    trials = [score(m, info["cost"][m]) for m in MODES]
    best = choose(trials)
    for s in trials:
        print(s)
    print("Selected", best.mode)
    with (ROOT / "p27choice.json").open("x") as out:
        print(
            json.dumps(
                {"mode": best.mode, "trials": [asdict(x) for x in trials], **info}, indent=2
            ),
            file=out,
        )


def locked() -> Policy:
    obj = json.loads((ROOT / "p27choice.json").read_text())
    scores = [
        Score(s["mode"], Counts(**s["mc"]), Counts(**s["tf"]), s["public"], s["first"], s["second"])
        for s in obj["trials"]
    ]
    if parent().mode != "focus" or retrieval() != "precision" or choose(scores).mode != obj["mode"]:
        raise ValueError("Selection drift")
    return Policy(obj["mode"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=[*KEYS, "cost", "select"])
    key = parser.parse_args().key
    set_all_seeds(1234)
    if key == "cost":
        cost()
    elif key == "select":
        select()
    else:
        run(key)
