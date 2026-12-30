import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.candidate19 import Candidate
from telco.diagnose import DATABASE, Dataset
from telco.guard20 import CHOICE, TRUTH, Guard
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.replay import Replay
from telco.run20 import Option, combine, plan
from telco.runner import DATA
from telco.runner15 import Run
from telco.trial20 import DEV, grade, run, subset, unpack
from telco.verify19 import hits


def select(items: list[Option]) -> Option:
    if len({x.mode for x in items}) != len(items):
        raise ValueError("Repeated choice")
    for x in items:
        Guard(x.mode)
        if not (
            0 <= x.minority <= 100
            and x.tokens > 0
            and all(0 <= v <= 200 for v in (x.mc, x.rotated, x.stable, x.tf))
        ):
            raise ValueError("Bad count")
    ok = [v for v in items if v.tokens < 10000]
    if not ok:
        raise ValueError("No feasible budget")
    limit = max(min(v.mc, v.rotated) for v in ok) - 2
    return max(
        (x for x in ok if min(x.mc, x.rotated) >= limit),
        key=lambda x: (x.tf, x.minority, x.stable, x.mc + x.rotated, -x.tokens, x.mode),
    )


def pick(kind: str, tag: str) -> str:
    return tag + "-plain" if kind == "tf" else "safe-" + tag


def runs(name: str, mode: str) -> list[Run]:
    return [
        replace(x, name="b20" + x.name[3:], old="b20official" if name == "repeat" else x.old)
        for x in plan(name, mode)
    ]


def study(root: Path, key: str, model: Meter) -> None:
    bank, control = DEV[key]
    data = Dataset.load(root / bank)
    audit(data.source, root / control)
    ref = {s.key: s for s in Snapshot.load(root / control)}
    search = Replay(DATABASE, root / control / "trace.jsonl", data.source)
    out = root / ("b20dev" + key)
    out.mkdir()
    stats: dict[str, dict[str, int]] = {}
    predictions: dict[str, list[str]] = {}
    for kind in ("tf", "mc", "rotate"):
        path = root / ("p20dev" + key) / (kind + ".csv")
        questions = Dataset.load(path).questions
        if subset(data.questions, kind, 100) != questions:
            raise ValueError("Sample mismatch")
        src = subset(data.questions, "tf" if kind == "tf" else "mc", 100)
        for tag in TRUTH if kind == "tf" else CHOICE:
            name = kind + tag
            rows = run(path, out / name, model, search, Guard(pick(kind, tag)))
            if any(s.ids != ref[s.key].ids or s.texts != ref[s.key].texts for s in rows):
                raise ValueError("Different retrieval")
            valid = grade(src, data.labels, questions, rows)
            stats[name] = {"correct": sum(bool(v) for v in valid)}
            chosen = [unpack(q, x) for q, x in zip(questions, rows, strict=True)]
            if kind == "tf":
                for t in ("TRUE", "FALSE"):
                    stats[name][t] = sum(
                        bool(x) and data.labels[q.id] == t
                        for x, q in zip(valid, questions, strict=True)
                    )
            if kind == "rotate":
                stats[name]["same"] = sum(
                    a == b for a, b in zip(chosen, predictions[tag], strict=True)
                )
            predictions[tag] = chosen
            print(name, stats[name], flush=True)
    (out / "report.json").write_text(json.dumps(stats, indent=2) + "\n")


def decide(root: Path) -> None:
    data = Dataset.load(DATA / "Test.csv")
    audit(data.source, root / "a18public")
    costs = dict.fromkeys((*TRUTH, *CHOICE), 0)
    if data.labels or len(data.questions) != 100:
        raise ValueError("Unexpected official input")
    for q, s in zip(data.questions, Snapshot.load(root / "a18public"), strict=True):
        if q.id != s.key:
            raise ValueError("Key mismatch")
        for tag in CHOICE if q.options else TRUTH:
            strategy = Guard(pick("mc" if q.options else "tf", tag))
            costs[tag] += strategy(q, hits(s), 4096).n_tokens
    panels = [json.loads((root / ("b20dev" + k) / "report.json").read_text()) for k in DEV]
    opts = [combine(t + "-" + m, panels, costs[t] + costs[m]) for t in TRUTH for m in CHOICE]
    choice = select(opts)
    print(choice, flush=True)
    with (root / "b20choice.json").open("x") as f:
        json.dump(
            {
                "selected": asdict(choice),
                "options": [asdict(x) for x in opts],
                "costs": costs,
                "panels": panels,
                "criteria": "Same strict gate as 20a",
            },
            f,
            indent=2,
        )


def locked(root: Path) -> Option:
    info = json.loads((root / "b20choice.json").read_text())
    best = select([Option(**x) for x in info["options"]])
    if asdict(best) != info["selected"]:
        raise ValueError("Selection drift")
    return best


if __name__ == "__main__":
    root = Path("../runs")
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="+")
    tasks = parser.parse_args().tasks
    if tasks == ["decide"]:
        decide(root)
    else:
        set_all_seeds(1234)
        model = Meter.load(DATA / "gemma", "cuda:0")
        for task in tasks:
            if task in DEV:
                study(root, task, model)
            else:
                mode = locked(root).mode
                engine = Candidate(root, Guard(mode))
                for job in runs(task, mode):
                    engine.evaluate(job, model)
