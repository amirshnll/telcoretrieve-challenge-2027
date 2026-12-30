import argparse
from collections import Counter
from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.adaptive24 import locked
from telco.diagnose import Dataset
from telco.mapping21 import Layout
from telco.order24 import save
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.report23 import check_evidence
from telco.run21 import replay
from telco.run24 import panels
from telco.runner import DATA
from telco.trial21 import ROOT, Strategy
from telco.trial23 import locked as old
from telco.verify19 import context


def swap(q: Question, template: str, body: str) -> Prompt:
    if not body.strip():
        raise ValueError("Empty context")
    prior = context(q, template)
    text = template.replace(prior, body, 1)
    cost = count_tokens(text)
    if context(q, text) != body or cost > 4096:
        raise ValueError("Invalid replacement")
    return Prompt([{"role": "user", "content": text}], text, cost, 1)


def attribution(a: bool, b: bool, c: bool, d: bool) -> str:
    if a == b == c == d:
        return "stable"
    if a == c and b == d:
        return "context"
    if a == b and c == d:
        return "format"
    return "interaction"


@dataclass(frozen=True)
class Cross(Strategy):
    surface: Strategy
    alternate: dict[str, Snapshot]

    def prepare(self, q: Question, evidence: list[SearchResult], cap: int) -> tuple[Layout, Prompt]:
        layout, prompt = self.surface.prepare(q, evidence, cap)
        source = self.alternate[q.id]
        if source.ids != [x.doc_id for x in evidence] or source.texts != [x.text for x in evidence]:
            raise ValueError("Unequal retrieval")
        mixed = swap(q, prompt.input_prompt, context(q, source.prompt))
        if mixed.n_tokens > cap:
            raise ValueError("Excessive budget")
        return layout, mixed


def evaluate(mode: str) -> None:
    bank, folders = panels("fresh")
    data = Dataset.load(ROOT / bank)
    source = folders["24" if mode == "context" else "23"]
    other = {x.key: x for x in Snapshot.load(source)}
    strategy = Cross(mode, old() if mode == "context" else locked(), other)
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    strategy.run(data.source, ROOT / ("p24cross" + mode), replay(data, source.name), model)


def report() -> None:
    bank, folders = panels("fresh")
    data = Dataset.load(ROOT / bank)
    paths = (folders["23"], ROOT / "p24crosscontext", ROOT / "p24crossformat", folders["24"])
    runs = [Snapshot.load(p) for p in paths]
    counts: Counter[str] = Counter()
    prior_errors = {x.id for x in data.cases(paths[0], None) if x.outcome.value == "compression"}
    for q, a, b, c, d in zip(data.questions, *runs, strict=True):
        for x in (b, c, d):
            check_evidence(a, x)
            check_evidence(x, a)
        if b.prompt != swap(q, a.prompt, context(q, d.prompt)).input_prompt:
            raise ValueError("Context drift")
        if c.prompt != swap(q, d.prompt, context(q, a.prompt)).input_prompt:
            raise ValueError("Template drift")
        y = data.labels[q.id]
        flags = [x.answer == y for x in (a, b, c, d)]
        counts[attribution(*flags)] += 1
        counts["n"] += 1
        counts["prior_errors"] += int(q.id in prior_errors)
        for k, ok in zip(("23", "context_only", "format_only", "24"), flags, strict=True):
            counts[k] += int(ok)
            if q.id in prior_errors:
                counts["recovered_" + k] += int(ok)
    print(counts)
    save("isolation", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["context", "format", "report"])
    task = parser.parse_args().mode
    if task == "report":
        report()
    else:
        evaluate(task)
