import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.anchor24 import GAP, locate_amount, portion, sentence
from telco.audit import audit
from telco.claim20 import split_claim
from telco.diagnose import Dataset
from telco.mapping21 import Layout
from telco.match23 import actor, sentences
from telco.meaning import VALUE
from telco.policy23 import Policy as Previous
from telco.policy24 import pack, pivot
from telco.reconcile import Snapshot
from telco.refine24 import Policy as Refined
from telco.reliability import Meter
from telco.run21 import replay
from telco.runner import DATA
from telco.trial21 import ROOT, Strategy
from telco.trial23 import development, pair_counts
from telco.trial24 import Score
from telco.verify19 import context, hits

MODES = ("protect", "field", "quote", "tight")


@dataclass(frozen=True)
class Policy(Strategy):
    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError("Invalid mode")

    def decide(
        self, q: Question, evidence: list[SearchResult], cap: int
    ) -> tuple[Layout, Prompt, str]:
        prior, source, route = Previous("align").decide(q, evidence, cap)
        stem, negative = split_claim(q.question)
        task = source.input_prompt.splitlines()[-1]
        texts = tuple(x.text for x in evidence)
        pair = pivot(q, texts)
        body = context(prior.question, source.input_prompt)
        label = "format"
        layout = prior
        if negative:
            return prior, source, "inverted"
        if pair:
            if self.mode == "protect":
                return prior, source, "protected"
            body = pair.render()
            layout = Layout.make(q, "front", body)
            task = "Letter only." if q.options else "Compare both values in order. TRUE or FALSE?"
            label = "pair"
        elif q.options and GAP.search(stem):
            if self.mode == "protect" or not (line := locate_amount(q, texts)):
                return prior, source, "protected"
            value = VALUE.search(line)
            if value and self.mode in ("quote", "tight"):
                line = portion(line, value[0])
            body = line
            layout = Layout.make(q, "front", body)
            task = "Letter only."
            label = "quantity"
        elif task.startswith("Are ["):
            if self.mode == "protect":
                return prior, source, "protected"
            if route == "actor":
                if self.mode == "tight" and (match := actor(stem, sentences(texts))):
                    body = sentence(body, match[1])
                    label = "actor"
                else:
                    return prior, source, "protected"
            elif self.mode in ("quote", "tight") and (unit := VALUE.search(body)):
                body = portion(body, unit[0])
                label = "quantity"
            elif self.mode == "field":
                return prior, source, "protected"
        else:
            return Refined("guard").decide(q, evidence, cap)
        result = pack(layout.question, body, task, False)
        if result.n_tokens > min(cap, source.n_tokens + 12):
            return prior, source, "fallback"
        return layout, result, label

    def prepare(self, q: Question, evidence: list[SearchResult], cap: int) -> tuple[Layout, Prompt]:
        layout, prompt, _ = self.decide(q, evidence, cap)
        return layout, prompt


def choose(trials: list[Score]) -> Score:
    modes = MODES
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


def cost() -> None:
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
        for mode in MODES:
            strategy = Policy(mode)
            _, prompt, route = strategy.decide(q, hits(x), 4096)
            totals[mode] += prompt.n_tokens
            routes[mode + "." + route] += 1
    print(totals, routes, flush=True)
    if min(totals.values()) >= 9500:
        raise ValueError("No feasible cost")
    with (ROOT / "p24finalcost.json").open("x") as out:
        json.dump({"cost": totals, "routes": routes}, out, indent=2)


def run(key: str) -> None:
    data = development(key)
    if len(data.labels) != 100:
        raise ValueError("Incomplete development input")
    search = replay(data, "p23" + key + "align")
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for mode in MODES:
        folder = ROOT / ("p24" + key + mode)
        strategy = Policy(mode)
        strategy.run(data.source, folder, search, model)


def select() -> None:
    costs = json.loads((ROOT / "p24finalcost.json").read_text())["cost"]
    trials = []
    for mode in MODES:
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
    best = choose(trials)
    print(trials, best)
    with (ROOT / "p24final.json").open("x") as out:
        json.dump({"trials": [asdict(x) for x in trials], "mode": best.mode}, out, indent=2)


def locked() -> Policy:
    obj = json.loads((ROOT / "p24final.json").read_text())
    best = choose([Score(**x) for x in obj["trials"]])
    if obj["mode"] != best.mode:
        raise ValueError("Policy drift")
    return Policy(best.mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=["dev", "practice", "cost", "select"])
    args = parser.parse_args()
    key = args.key
    if key == "cost":
        cost()
    elif key == "select":
        select()
    else:
        run(key)
