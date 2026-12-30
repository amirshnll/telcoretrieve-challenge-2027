import json
import re
from dataclasses import asdict, dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.claim20 import split_claim
from telco.diagnose import Dataset
from telco.evidence22 import Search22, form, scope, select
from telco.mapping21 import Layout
from telco.policy22 import Score, compose
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.run21 import replay
from telco.runner import DATA
from telco.trial21 import ROOT, Strategy
from telco.verify19 import context

ACTOR = re.compile(r"\b(?:[Tt]he )?([A-Z][A-Z0-9-]{1,14}) (?:shall|must|has to|is required to) ")
OPTIONS = ("roles", "paired")


def binding(source: str, claim: str) -> tuple[str, str] | None:
    if scope(source) != scope(claim):
        return None
    a, b = ACTOR.findall(source), ACTOR.findall(claim)
    if len(a) != 1 or len(b) != 1:
        return None
    if form(ACTOR.sub(" ", source)) != form(ACTOR.sub(" ", claim)):
        return None
    return a[0], b[0]


def eligible(kind: str, value: str) -> bool:
    return kind != "gloss" or not re.match(
        r"^(?:description|note|example|known .*consumers|aspect|step|figure|table|"
        r"issue|solution|requirement|editor|request uri|operation name|enhancement|"
        r"scenario|input|output|use case|procedure name)\b",
        value,
        re.IGNORECASE,
    )


def choose(values: list[Score]) -> Score:
    if (
        len(values) != 2
        or {x.mode for x in values} != set(OPTIONS)
        or any(x.cost < 1 or not 0 <= x.mc <= 50 or not 0 <= x.tf <= 50 for x in values)
    ):
        raise ValueError("Invalid trial")
    return max(
        (x for x in values if x.cost < 10000),
        key=lambda x: (x.tf + x.mc, min(x.tf, x.mc), -x.cost, x.mode),
    )


@dataclass(frozen=True)
class Bound(Strategy):
    def __post_init__(self) -> None:
        if self.mode not in OPTIONS:
            raise ValueError("Unsupported choice")

    def prepare(self, q: Question, evidence: list[SearchResult], cap: int) -> tuple[Layout, Prompt]:
        original, base = Strategy("front").prepare(q, evidence, cap)
        stem, inverted = split_claim(q.question)
        if inverted:
            return original, base
        role, body = select(stem, tuple(h.text for h in evidence))
        prior = context(original.question, base.input_prompt)
        task = "Letter only." if q.options else "TRUE or FALSE?"
        extra = 0
        if role == "rule" and not q.options and (pair := binding(body, stem)):
            task = f"Source [{pair[0]}], claim [{pair[1]}]. Same actor? TRUE or FALSE?"
            extra = 18
        elif role == "table" and (";" in body or "|" not in prior or " = No" in body):
            if self.mode == "paired":
                task = "Compare literal values in order. " + task
                extra = 8
        elif role == "numeric" and self.mode == "paired" and "=" not in prior:
            if form(body) in form(prior):
                return original, base
        else:
            return original, base
        if count_tokens(body) > 120:
            return original, base
        layout = Layout.make(q, "front", body)
        prompt = compose(layout.question, body, task)
        return (
            (layout, prompt)
            if prompt.n_tokens <= min(cap, base.n_tokens + extra)
            else (original, base)
        )


def frozen() -> Bound:
    obj = json.loads((ROOT / "p22frozen.json").read_text())
    best = choose([Score(**x) for x in obj["trials"]])
    if obj["mode"] != best.mode:
        raise ValueError("Selection drift")
    return Bound(best.mode)


def develop() -> None:
    data = Dataset.load(ROOT / "p22bank/dev")
    public = Dataset.load(DATA / "Test.csv")
    if len(public.questions) != 100 or public.labels or len(data.labels) != 100:
        raise ValueError("Invalid sources")
    search = Search22(replay(public, "p21official"))
    costs = dict.fromkeys(OPTIONS, 0)
    for q in public.questions:
        evidence = search(q.question)
        for tag in OPTIONS:
            costs[tag] += Bound(tag).prepare(q, evidence, 4096)[1].n_tokens
    print(costs, flush=True)
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    trials = []
    for tag in OPTIONS:
        folder = ROOT / ("p22trial" + tag)
        Bound(tag).run(data.source, folder, Search22(replay(data, "p22dev18a")), model)
        a = b = 0
        for q, x in zip(data.questions, Snapshot.load(folder), strict=True):
            if x.answer == data.labels[q.id]:
                if q.options:
                    a += 1
                else:
                    b += 1
        trials.append(Score(tag, a, b, costs[tag]))
    best = choose(trials)
    with (ROOT / "p22frozen.json").open("x") as out:
        json.dump({"trials": [asdict(x) for x in trials], "mode": best.mode}, out, indent=2)
    print(frozen(), trials)


if __name__ == "__main__":
    develop()
