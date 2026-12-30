import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass

from open_telco_rag.challenge.seed import set_all_seeds

from telco import actors30
from telco.audit import audit
from telco.contrast29 import KEYS, aligned, frozen, source
from telco.diagnose import Dataset
from telco.policy30 import MODES, Policy
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.runner import DATA
from telco.trial21 import ROOT
from telco.trial25 import Counts
from telco.trial29 import locked as parent
from telco.verify19 import hits

PANELS = ("dev", "practice", *KEYS, *actors30.KEYS)


@dataclass(frozen=True)
class Score:
    mode: str
    mc: Counts
    tf: Counts
    stress: Counts
    public: int
    tokens: int
    actors: Counts
    split: tuple[int, int, int, int]

    def valid(self) -> bool:
        p = self.stress
        return (
            self.mc.valid()
            and self.tf.valid()
            and self.actors.valid()
            and len(self.split) == 4
            and all(0 <= v <= 25 for v in self.split)
            and sum(self.split[:2]) == self.tf.first
            and sum(self.split[2:]) == self.tf.second
            and min(self.public, self.tokens) > 0
            and 0 <= p.both <= min(p.first, p.second)
            and p.first + p.second - p.both <= 100
        )

    def rank(self) -> tuple[int, ...]:
        return (
            self.tf.both,
            min(self.tf.first, self.tf.second),
            self.actors.both,
            self.actors.first,
            self.actors.second,
            self.stress.both,
            min(self.stress.first, self.stress.second),
            self.tf.first + self.tf.second,
            self.stress.first + self.stress.second,
            -self.public,
            -self.tokens,
        )


def choose(scores: list[Score]) -> Score:
    if tuple(s.mode for s in scores) != MODES:
        raise ValueError("Incomplete trial")
    base = scores[0]
    if any(not s.valid() or s.mc != base.mc for s in scores):
        raise ValueError("Invalid trial or MC drift")
    return max(
        (
            s
            for s in scores
            if s.public < 10000
            and s.tf.retains(base.tf)
            and s.stress.retains(base.stress)
            and s.actors.retains(base.actors)
            and all(a >= b for a, b in zip(s.split, base.split, strict=True))
        ),
        key=Score.rank,
    )


def measure(a: list[bool], b: list[bool], n: int) -> Counts:
    if n <= 0 or len(a) != n or len(b) != n:
        raise ValueError("Missing contrast")
    return Counts(sum(a), sum(b), sum(x and y for x, y in zip(a, b, strict=True)))


def cost() -> None:
    data = Dataset.load(DATA / "Test.csv")
    ref = ROOT / "p29official"
    if len(data.questions) != 100 or data.labels:
        raise ValueError("Unexpected public input")
    audit(data.source, ref)
    totals: Counter[str] = Counter()
    routes: Counter[str] = Counter()
    for q, x in zip(data.questions, Snapshot.load(ref), strict=True):
        if q.id != x.key:
            raise ValueError("Mismatched ID")
        for mode in MODES:
            _, p, r = Policy(mode).decide(q, hits(x), 4096)
            if (mode == "base" or q.options) and p.input_prompt != x.prompt:
                raise ValueError("Baseline prompt drift")
            totals[mode] += p.n_tokens
            routes[mode + "." + r] += 1
    print(totals, routes)
    with (ROOT / "p30cost.json").open("x") as out:
        print(json.dumps({"cost": totals, "routes": routes}, indent=2), file=out)


def run(keys: list[str]) -> None:
    model = Meter.load(DATA / "gemma", "cuda:0")
    for key in keys:
        data = actors30.source(key) if key in actors30.KEYS else source(key)
        search = actors30.frozen(key) if key in actors30.KEYS else frozen(key)
        for mode in MODES:
            print(key, mode, flush=True)
            Policy(mode).run(data.source, ROOT / ("p30" + key + mode), search, model)


def score(mode: str, public: int) -> Score:
    groups: dict[str, list[bool]] = {}
    cost = 0
    for key in PANELS:
        data = actors30.source(key) if key in actors30.KEYS else source(key)
        path = ROOT / ("p30" + key + mode)
        cost += int(audit(data.source, path)["tokens"])
        ref = ROOT / ("p30" + key + "base" if key in actors30.KEYS else "p29" + key + "bound")
        for q, a, b in zip(data.questions, Snapshot.load(ref), Snapshot.load(path), strict=True):
            aligned(a, b)
            if q.id != b.key:
                raise ValueError("Misaligned claim")
            if (mode == "base" or q.options) and a != b:
                raise ValueError("Baseline drift")
            label = key + ("mc" if q.options else "tf")
            groups.setdefault(label, []).append(b.answer == data.labels[q.id])
            if not q.options:
                groups.setdefault(key + data.labels[q.id], []).append(b.answer == data.labels[q.id])
    return Score(
        mode,
        measure(groups["devmc"], groups["practicemc"], 50),
        measure(groups["devtf"], groups["practicetf"], 50),
        measure(groups["positivetf"], groups["negativetf"], 100),
        public,
        cost,
        measure(groups["subjecttf"], groups["swappedtf"], 50),
        (
            sum(groups["devTRUE"]),
            sum(groups["devFALSE"]),
            sum(groups["practiceTRUE"]),
            sum(groups["practiceFALSE"]),
        ),
    )


def select() -> None:
    info = json.loads((ROOT / "p30cost.json").read_text())
    scores = [score(m, info["cost"][m]) for m in MODES]
    best = choose(scores)
    for s in scores:
        print(s)
    print("Selected", best.mode)
    with (ROOT / "p30choice.json").open("x") as out:
        print(
            json.dumps(
                {"mode": best.mode, "trials": [asdict(x) for x in scores], **info}, indent=2
            ),
            file=out,
        )


def locked() -> Policy:
    obj = json.loads((ROOT / "p30choice.json").read_text())
    scores = [
        Score(
            s["mode"],
            Counts(**s["mc"]),
            Counts(**s["tf"]),
            Counts(**s["stress"]),
            s["public"],
            s["tokens"],
            Counts(**s["actors"]),
            tuple(s["split"]),
        )
        for s in obj["trials"]
    ]
    if (
        parent().mode != "bound"
        or choose(scores).mode != obj["mode"]
        or any(s.public != obj["cost"][s.mode] for s in scores)
    ):
        raise ValueError("Selection drift")
    return Policy(obj["mode"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="+", choices=[*PANELS, "cost", "select"])
    args = parser.parse_args()
    set_all_seeds(1234)
    if args.keys == ["cost"]:
        cost()
    elif args.keys == ["select"]:
        select()
    else:
        run(args.keys)
