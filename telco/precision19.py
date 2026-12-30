import argparse
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.challenge.tokens import count_tokens

from telco.candidate19 import Candidate
from telco.diagnose import Dataset
from telco.guard19 import focus
from telco.language14 import parse
from telco.nineteen import parts
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.runner import DATA
from telco.runner15 import Run
from telco.runner19 import experiments
from telco.shield19 import Shield, shared
from telco.verify19 import estimate

order = {"wide": 22, "medium": 18, "narrow": 16, "minimum": 14}


def window(q: ChallengeQuestion, body: str, budget: int) -> str:
    text = focus(q, body, budget)
    start = body.index(text)
    before = body[:start]
    clause = re.search(r"\b(?:not|except|unless|never|only|without)\s+$", before, re.IGNORECASE)
    return clause[0] + text if clause else text


@dataclass(frozen=True)
class Precision(Shield):
    def __post_init__(self) -> None:
        if self.mode not in order:
            raise ValueError("Invalid balance")

    def reduce(self, q: ChallengeQuestion, route: str, p: Prompt, cap: int) -> tuple[str, Prompt]:
        threshold, limit, fraction = 42, order[self.mode], 0.18
        body, _ = parts(q, p)
        words = len(re.findall(r"\w+", body))
        overlap = shared(parse(q.question).stem, body)
        strong = overlap >= 3 and overlap >= fraction * words
        basic = route in {"fallback", "guard_scope", "guard_quoted"}
        if basic and count_tokens(body) > threshold and not strong:
            snippet = window(q, body, limit)
            text = p.input_prompt.replace("Passages:\n" + body, "Passages:\n" + snippet, 1)
            n = count_tokens(text)
            if n > min(cap, 4096):
                raise ValueError("Excessive span")
            if n < p.n_tokens:
                return "clip", Prompt([{"role": "user", "content": text}], text, n, 1)
        if p.n_tokens > min(cap, 4096):
            raise ValueError("Excessive prompt")
        return "keep", p


def runset(name: str, mode: str) -> list[Run]:
    if name == "transfer":
        return [Run("p19transfer", "extra19align", "c19transfer", mode)]
    return [
        replace(r, name="c19" + r.name[3:], old="c19official" if name == "repeat" else r.old)
        for r in experiments(name, mode)
    ]


def choose(root: Path) -> None:
    data = Dataset.load(DATA / "Test.csv")
    source = Snapshot.load(root / "a18public")
    costs = {k: estimate(data, source, Precision(k)) for k in order}
    print(costs, flush=True)
    mode = max((k for k in order if costs[k]["tokens"] < 10000), key=lambda k: order[k])
    with (root / "c19choice.json").open("x") as f:
        json.dump(
            {
                "mode": mode,
                "screen": costs,
                "selection": "Largest feasible span",
                "criteria": "No accuracy loss, identical repeats.",
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    root = Path("../runs")
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="+")
    tasks = parser.parse_args().tasks
    if tasks == ["decide"]:
        choose(root)
    else:
        mode = json.loads((root / "c19choice.json").read_text())["mode"]
        engine = Candidate(root, Precision(mode))
        set_all_seeds(1234)
        model = Meter.load(DATA / "gemma", "cuda:0")
        for task in tasks:
            for run in runset(task, mode):
                engine.evaluate(run, model)
