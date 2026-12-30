import json
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens

from telco.diagnose import Dataset
from telco.guard19 import focus
from telco.language14 import parse
from telco.nineteen import parts
from telco.reconcile import Snapshot
from telco.runner15 import Run
from telco.runner19 import DEV, experiments
from telco.shield19 import Shield, shared

variants = {
    "span": (34, 22, 0.42),
    "localized": (36, 20, 0.33),
    "careful": (36, 19, 0.27),
    "short": (30, 18, 0.36),
}


@dataclass(frozen=True)
class Balanced(Shield):
    def __post_init__(self) -> None:
        if self.mode not in variants:
            raise ValueError("Invalid balance")

    def reduce(self, q: ChallengeQuestion, route: str, p: Prompt, cap: int) -> tuple[str, Prompt]:
        threshold, limit, fraction = variants[self.mode]
        body, _ = parts(q, p)
        words = len(re.findall(r"\w+", body))
        overlap = shared(parse(q.question).stem, body)
        strong = overlap >= 4 and overlap >= fraction * words
        basic = route in {"fallback", "guard_scope", "guard_quoted"}
        if basic and count_tokens(body) > threshold and not strong:
            snippet = focus(q, body, limit)
            text = p.input_prompt.replace("Passages:\n" + body, "Passages:\n" + snippet, 1)
            n = count_tokens(text)
            if n > min(cap, 4096):
                raise ValueError("Excessive span")
            if n < p.n_tokens:
                return "clip", Prompt([{"role": "user", "content": text}], text, n, 1)
        if p.n_tokens > min(cap, 4096):
            raise ValueError("Excessive prompt")
        return "keep", p


def plan(name: str, mode: str) -> list[Run]:
    return [
        replace(r, name="b19" + r.name[3:], old="b19official" if name == "repeat" else r.old)
        for r in experiments(name, mode)
    ]


def select(costs: dict[str, tuple[int, int]]) -> str:
    feasible = [
        k for k, (tokens, changes) in costs.items() if 0 < tokens < 10000 and 0 <= changes <= 400
    ]
    if not feasible:
        raise ValueError("No feasible budget")
    return min(feasible, key=lambda k: (costs[k][1], -costs[k][0], k))


def screen(root: Path) -> None:
    costs: dict[str, tuple[int, int]] = {}
    info: dict[str, dict[str, int]] = {}
    for mode in variants:
        strategy = Balanced(mode)
        counts: Counter[str] = Counter()
        for bank, base in (*DEV, ("../data/Test.csv", "a18public")):
            data = Dataset.load(root / bank)
            prefix = "dev" if data.labels else "public"
            logs = [
                json.loads(line) for line in (root / base / "routes.jsonl").read_text().splitlines()
            ]
            for q, s, rec in zip(data.questions, Snapshot.load(root / base), logs, strict=True):
                if q.id != s.key or rec["id"] != q.id:
                    raise ValueError("Alignment failure")
                p = Prompt(
                    [{"role": "user", "content": s.prompt}], s.prompt, count_tokens(s.prompt), 1
                )
                route, new = strategy.reduce(q, rec["route"], p, 4096)
                counts[prefix + "_" + route] += 1
                counts[prefix + "_tokens"] += new.n_tokens
        if (
            counts["dev_keep"] + counts["dev_clip"] != 400
            or counts["public_clip"] + counts["public_keep"] != 100
        ):
            raise ValueError("Incomplete screening")
        costs[mode] = (counts["public_tokens"], counts["dev_clip"])
        info[mode] = dict(counts)
        print(mode, counts, flush=True)
    choice = select(costs)
    with (root / "b19choice.json").open("x") as f:
        json.dump(
            {
                "mode": choice,
                "screen": info,
                "method": "Minimize dev prompt changes under budget, then retain context",
                "criteria": json.loads((root / "p19choice.json").read_text())["acceptance"],
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    screen(Path("../runs"))
