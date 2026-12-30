import json
from dataclasses import asdict, dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.bound22 import binding, frozen
from telco.claim20 import split_claim
from telco.diagnose import Dataset
from telco.evidence22 import Search22, select
from telco.mapping21 import Layout
from telco.policy22 import Revised, Score, compose
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.run21 import replay
from telco.runner import DATA
from telco.trial21 import ROOT, Strategy
from telco.verify19 import context


def prefer(a: Score, b: Score) -> Score:
    return max(
        (s for s in (a, b) if 0 < s.cost < 10000),
        key=lambda s: (s.mc + s.tf, min(s.mc, s.tf), -s.cost),
    )


@dataclass(frozen=True)
class Hybrid(Strategy):
    def prepare(self, q: Question, evidence: list[SearchResult], cap: int) -> tuple[Layout, Prompt]:
        original, base = Strategy("front").prepare(q, evidence, cap)
        stem, inverted = split_claim(q.question)
        role, body = select(stem, tuple(x.text for x in evidence))
        if inverted:
            return original, base
        if not q.options and role == "rule" and (values := binding(body, stem)):
            task = f"Do the actors match? [{values[0]}] vs [{values[1]}]. TRUE or FALSE?"
            pin = compose(q, body, task)
            if pin.n_tokens <= min(cap, base.n_tokens + 25):
                return original, pin
        if role == "table":
            return frozen().prepare(q, evidence, cap)
        if q.options and "=" not in context(original.question, base.input_prompt):
            return Revised("compact").prepare(q, evidence, cap)
        return original, base


def selected() -> Strategy:
    data = json.loads((ROOT / "p22selected.json").read_text())
    a, b = [Score(**row) for row in data["trials"]]
    if a.mode != frozen().mode or b.mode != "hybrid" or prefer(a, b).mode != data["mode"]:
        raise ValueError("Invalid selection")
    return Hybrid("hybrid") if data["mode"] == "hybrid" else frozen()


def develop() -> None:
    data = Dataset.load(ROOT / "p22bank/dev")
    public = Dataset.load(DATA / "Test.csv")
    if len(public.questions) != 100 or public.labels or len(data.labels) != 100:
        raise ValueError("Invalid sources")
    search = Search22(replay(public, "p21official"))
    policy = Hybrid("hybrid")
    cost = sum(policy.prepare(q, search(q.question), 4096)[1].n_tokens for q in public.questions)
    print(cost, flush=True)
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    folder = ROOT / "p22trialhybrid"
    policy.run(data.source, folder, Search22(replay(data, "p22dev18a")), model)
    mc = tf = 0
    for q, x in zip(data.questions, Snapshot.load(folder), strict=True):
        if x.answer == data.labels[q.id]:
            if q.options:
                mc += 1
            else:
                tf += 1
    obj = json.loads((ROOT / "p22frozen.json").read_text())
    a = next(Score(**x) for x in obj["trials"] if x["mode"] == frozen().mode)
    b = Score("hybrid", mc, tf, cost)
    with (ROOT / "p22selected.json").open("x") as out:
        json.dump({"trials": [asdict(a), asdict(b)], "mode": prefer(a, b).mode}, out, indent=2)
    print(selected(), a, b)


if __name__ == "__main__":
    develop()
