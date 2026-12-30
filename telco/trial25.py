import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass

from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.diagnose import Dataset
from telco.policy25 import MODES, Policy, shell
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.report23 import check_evidence
from telco.run21 import replay
from telco.runner import DATA
from telco.trial21 import ROOT
from telco.trial23 import development, pair_counts
from telco.verify19 import hits


@dataclass(frozen=True)
class Counts:
    first: int
    second: int
    both: int

    def valid(self) -> bool:
        return 0 <= self.both <= min(self.first, self.second) and (
            self.first + self.second - self.both <= 50
        )

    def retains(self, base: "Counts") -> bool:
        return (
            self.first >= base.first and self.second >= base.second and self.both >= base.both
        )


def measure(first: list[bool], second: list[bool]) -> Counts:
    if len(first) != 50 or len(second) != 50:
        raise ValueError("Incomplete type")
    return Counts(*pair_counts(first, second))


@dataclass(frozen=True)
class Score:
    mode: str
    mc: Counts
    tf: Counts
    public: int
    first: int
    second: int

    def rank(self) -> tuple[int, ...]:
        a = self.mc.first + self.tf.first
        b = self.mc.second + self.tf.second
        return (
            int(min(a, b) > 92),
            self.mc.both + self.tf.both,
            min(a, b),
            a + b,
            self.mc.both,
            -self.public,
            -self.first - self.second,
            -MODES.index(self.mode),
        )


def choose(scores: list[Score]) -> Score:
    if len(scores) != len(MODES) or {s.mode for s in scores} != set(MODES):
        raise ValueError("Missing or repeated variant")
    base = next(s for s in scores if s.mode == "base")
    for s in scores:
        if not s.mc.valid() or not s.tf.valid() or min(s.first, s.second, s.public) < 1:
            raise ValueError("Invalid trial")
    return max(
        (s for s in scores if s.public < 10000 and s.mc.retains(base.mc) and s.tf.retains(base.tf)),
        key=Score.rank,
    )


def cost() -> None:
    data = Dataset.load(DATA / "Test.csv")
    ref = ROOT / "p23official"
    if data.labels or len(data.questions) != 100:
        raise ValueError("Unexpected public input")
    audit(data.source, ref)
    totals: Counter[str] = Counter()
    routes: Counter[str] = Counter()
    for q, x in zip(data.questions, Snapshot.load(ref), strict=True):
        if q.id != x.key:
            raise ValueError("Mismatched ID")
        for mode in MODES:
            _, prompt, route = Policy(mode).decide(q, hits(x), 4096)
            if shell(q, prompt.input_prompt) != shell(q, x.prompt):
                raise ValueError("Public template drift")
            if mode == "base" and prompt.input_prompt != x.prompt:
                raise ValueError("Base drift")
            totals[mode] += prompt.n_tokens
            routes[mode + "." + route] += 1
    print(totals, routes)
    with (ROOT / "p25cost.json").open("x") as out:
        json.dump({"cost": totals, "routes": routes}, out, indent=2)


def run(key: str) -> None:
    data = development(key)
    search = replay(data, "p23" + key + "align")
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for mode in MODES[1:]:
        print(mode, flush=True)
        Policy(mode).run(data.source, ROOT / ("p25" + key + mode), search, model)


def score(mode: str, public: int) -> Score:
    mc: list[list[bool]] = []
    tf: list[list[bool]] = []
    refs = []
    costs = []
    for key in ("dev", "practice"):
        data = development(key)
        ref = ROOT / ("p23" + key + "align")
        path = ref if mode == "base" else ROOT / ("p25" + key + mode)
        costs.append(int(audit(data.source, path)["tokens"]))
        refs.append([(q.options, data.labels[q.id]) for q in data.questions])
        mc.append([])
        tf.append([])
        for q, x, y in zip(data.questions, Snapshot.load(ref), Snapshot.load(path), strict=True):
            check_evidence(x, y)
            check_evidence(y, x)
            if shell(q, x.prompt) != shell(q, y.prompt) or y.key != q.id:
                raise ValueError("Development drift")
            (mc if q.options else tf)[-1].append(y.answer == data.labels[q.id])
    if refs[0] != refs[1]:
        raise ValueError("Unpaired development data")
    return Score(mode, measure(*mc), measure(*tf), public, *costs)


def select() -> None:
    costs = json.loads((ROOT / "p25cost.json").read_text())["cost"]
    scores = [score(m, costs[m]) for m in MODES]
    best = choose(scores)
    for s in scores:
        print(s)
    print("Selected", best.mode)
    with (ROOT / "p25choice.json").open("x") as out:
        json.dump({"trials": [asdict(x) for x in scores], "mode": best.mode}, out, indent=2)


def locked() -> Policy:
    obj = json.loads((ROOT / "p25choice.json").read_text())
    scores = [
        Score(x["mode"], Counts(**x["mc"]), Counts(**x["tf"]), x["public"], x["first"], x["second"])
        for x in obj["trials"]
    ]
    if obj["mode"] != choose(scores).mode:
        raise ValueError("Selection drift")
    return Policy(obj["mode"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["dev", "practice", "cost", "select"])
    task = parser.parse_args().task
    if task == "cost":
        cost()
    elif task == "select":
        select()
    else:
        run(task)
