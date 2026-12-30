import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.candidate19 import Candidate
from telco.challenger20 import locked
from telco.diagnose import Dataset
from telco.eighteen import Policy as Previous
from telco.guard20 import Guard
from telco.nineteen import parts
from telco.precision19 import Precision, window
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.run20 import plan
from telco.runner import DATA
from telco.runner15 import Run
from telco.verify19 import hits


def compact(q: ChallengeQuestion, body: str, budget: int, cap: int) -> Prompt:
    snippet = window(q, body, budget)
    options = "".join(f"\n{k}. {v}" for k, v in q.options.items())
    text = f"{snippet}\n\n{q.question}{options}\nLetter only."
    n = count_tokens(text)
    if n > min(4096, cap) or not snippet.strip():
        raise ValueError("Invalid budget")
    return Prompt([{"role": "user", "content": text}], text, n, 1)


def choose_limit(costs: dict[int, int]) -> int:
    return max(size for size, total in costs.items() if 0 < total < 10000 and 12 <= size <= 36)


def prepare(key: str, mode: str) -> list[Run]:
    return [
        replace(x, name="c20" + x.name[3:], old="c20official" if key == "repeat" else x.old)
        for x in plan(key, mode)
    ]


@dataclass(frozen=True)
class Support(Guard):
    def __post_init__(self) -> None:
        if not self.mode.isdigit() or not 12 <= int(self.mode) <= 36:
            raise ValueError("Invalid limit")

    def choose(
        self, q: ChallengeQuestion, hits: list[SearchResult], cap: int
    ) -> tuple[str, Prompt]:
        if not q.options:
            return Guard("exact-plain").choose(q, hits, cap)
        route, prior = Previous("align").choose(q, hits, 4096)
        name, _ = Precision("medium").reduce(q, route, prior, 4096)
        if name == "keep":
            if prior.n_tokens > cap:
                raise ValueError("Excessive budget")
            return name, prior
        body, _ = parts(q, prior)
        return "expanded", compact(q, body, int(self.mode), cap)


def decide(root: Path) -> None:
    if locked(root).mode != "exact-plain":
        raise ValueError("Mismatched truth policy")
    data = Dataset.load(DATA / "Test.csv")
    audit(data.source, root / "a18public")
    base = Snapshot.load(root / "a18public")
    if len(base) != 100 or data.labels:
        raise ValueError("Invalid screen")
    costs = dict.fromkeys(range(14, 32, 2), 0)
    for q, s in zip(data.questions, base, strict=True):
        if q.id != s.key:
            raise ValueError("Input drift")
        evidence = hits(s)
        if not q.options:
            n = Guard("exact-plain")(q, evidence, 4096).n_tokens
            for k in costs:
                costs[k] += n
        else:
            route, p = Previous("align").choose(q, evidence, 4096)
            name, _ = Precision("medium").reduce(q, route, p, 4096)
            body, _ = parts(q, p)
            for k in costs:
                costs[k] += p.n_tokens if name == "keep" else compact(q, body, k, 4096).n_tokens
    limit = choose_limit(costs)
    print(limit, costs)
    with (root / "c20choice.json").open("x") as f:
        json.dump(
            {
                "costs": costs,
                "mode": str(limit),
                "tokens": costs[limit],
                "criterion": "Maximize clipped span under budget. Keep the 20b truth policy.",
            },
            f,
            indent=2,
        )


def selection(root: Path) -> tuple[str, int]:
    obj = json.loads((root / "c20choice.json").read_text())
    costs = {int(k): int(v) for k, v in obj["costs"].items()}
    k = choose_limit(costs)
    if (str(k), costs[k]) != (obj["mode"], obj["tokens"]):
        raise ValueError("Budget drift")
    return str(k), costs[k]


if __name__ == "__main__":
    root = Path("../runs")
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="+")
    tasks = parser.parse_args().tasks
    if tasks == ["decide"]:
        decide(root)
    else:
        mode, _ = selection(root)
        engine = Candidate(root, Support(mode))
        set_all_seeds(1234)
        model = Meter.load(DATA / "gemma", "cuda:0")
        for group in tasks:
            for job in prepare(group, mode):
                engine.evaluate(job, model)
