import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.candidate19 import Candidate
from telco.diagnose import Dataset
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.runner import DATA
from telco.runner15 import Run
from telco.runner19 import experiments
from telco.trial20 import DEV
from telco.twenty import MC, TF, Policy
from telco.verify19 import hits


@dataclass(frozen=True)
class Option:
    mode: str
    tf: int
    minority: int
    mc: int
    rotated: int
    stable: int
    tokens: int


def choose(options: list[Option]) -> Option:
    if len({x.mode for x in options}) != len(options):
        raise ValueError("Repeated option")
    for x in options:
        Policy(x.mode)
        if not (
            0 <= x.minority <= 100
            and x.tokens > 0
            and all(0 <= v <= 200 for v in (x.mc, x.rotated, x.stable, x.tf))
        ):
            raise ValueError("Bad score")
    ok = [x for x in options if x.tokens < 10000]
    if not ok:
        raise ValueError("No feasible budget")
    best = max(min(x.mc, x.rotated) for x in ok)
    return max(
        (x for x in ok if min(x.mc, x.rotated) >= best - 2),
        key=lambda x: (x.tf, x.minority, x.stable, x.mc + x.rotated, -x.tokens, x.mode),
    )


def combine(mode: str, groups: list[dict[str, dict[str, int]]], tokens: int) -> Option:
    if len(groups) != 2:
        raise ValueError("Missing groups")
    tf, mc = mode.split("-")

    def total(tag: str, k: str = "correct") -> int:
        return sum(g[tag][k] for g in groups)

    a, b = total("tf" + tf, "TRUE"), total("tf" + tf, "FALSE")
    if a + b != total("tf" + tf):
        raise ValueError("Inconsistent totals")
    return Option(
        mode,
        a + b,
        min(a, b),
        total("mc" + mc),
        total("rotate" + mc),
        total("rotate" + mc, "same"),
        tokens,
    )


def gate(cost: int, tf: int, stability: int, primary: int, stress: int, repeat: bool) -> bool:
    return 0 < cost < 10000 and min(tf, stability) > 0 and min(primary, stress) >= 0 and repeat


def screen(root: Path) -> dict[str, int]:
    data = Dataset.load(DATA / "Test.csv")
    audit(data.source, root / "a18public")
    rows = Snapshot.load(root / "a18public")
    if data.labels or len(rows) != 100:
        raise ValueError("Bad input")
    costs = dict.fromkeys((*TF, *MC), 0)
    for q, s in zip(data.questions, rows, strict=True):
        if q.id != s.key:
            raise ValueError("Invalid source order")
        evidence = hits(s)
        for tag in MC if q.options else TF:
            policy = Policy("contrast-" + tag if q.options else tag + "-front")
            costs[tag] += policy(q, evidence, 4096).n_tokens
    return costs


def decide(root: Path) -> None:
    costs = screen(root)
    groups = [json.loads((root / ("p20dev" + k) / "report.json").read_text()) for k in DEV]
    options = [combine(t + "-" + m, groups, costs[t] + costs[m]) for t in TF for m in MC]
    best = choose(options)
    obj = {
        "selected": asdict(best),
        "costs": costs,
        "panels": groups,
        "options": [asdict(x) for x in options],
        "criteria": "Strict gains on primary TF and official rotation versus every control, "
        "no primary or stress loss, under 100 mean official tokens and repeat parity.",
    }
    with (root / "p20choice.json").open("x") as f:
        json.dump(obj, f, indent=2)
    print(best, flush=True)


def locked(root: Path) -> Option:
    info = json.loads((root / "p20choice.json").read_text())
    selected = choose([Option(**x) for x in info["options"]])
    if asdict(selected) != info["selected"]:
        raise ValueError("Selection mismatch")
    return selected


def plan(name: str, mode: str) -> list[Run]:
    if name in ("primary", "stress"):
        return [Run("p20bank/" + name, "p20" + name + "18a", "p20" + name, mode)]
    if name == "fresh":
        return [Run("p20bank/primary", "", "p20fresh", mode)]
    if name == "transfer":
        return [Run("p19transfer", "extra19align", "p20transfer", mode)]
    if name not in ("official", "repeat", "main", "alt", "legacy", "history"):
        raise ValueError("Unknown group")
    return [
        replace(r, name="p20" + r.name[3:], old="p20official" if name == "repeat" else r.old)
        for r in experiments(name, mode)
    ]


if __name__ == "__main__":
    root = Path("../runs")
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="+")
    tasks = parser.parse_args().tasks
    if tasks == ["decide"]:
        decide(root)
    else:
        mode = locked(root).mode
        engine = Candidate(root, Policy(mode))
        set_all_seeds(1234)
        model = Meter.load(DATA / "gemma", "cuda:0")
        for task in tasks:
            for run in plan(task, mode):
                engine.evaluate(run, model)
