import argparse
import json
from pathlib import Path

from open_telco_rag.challenge.seed import set_all_seeds

from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.runner import DATA
from telco.runner15 import Run
from telco.runner17 import evaluate, plans
from telco.verify15 import check_replay
from telco.verify16 import write
from telco.verify17 import validate


def controls(batch: str) -> list[Run]:
    if batch not in {"paired", "history", "early", "recent"}:
        raise ValueError("Synthetic comparisons only")
    return [
        Run(r.bank, r.name, "p17control" + r.name[3:], "stable") for r in plans(batch, "focused")
    ]


def alignment(
    first: list[Snapshot], second: list[Snapshot], sources: list[str], targets: list[str]
) -> tuple[int, int]:
    changed = affected = 0
    for a, b, x, y in zip(first, second, sources, targets, strict=True):
        check_replay(a, b, len(a.ids), False)
        if x.startswith("semantic_"):
            if y != "fallback":
                raise ValueError("Unexpected fallback")
        elif x != y or a.prompt != b.prompt:
            raise ValueError("Unrelated change")
        if a.prompt == b.prompt and a.answer != b.answer:
            raise ValueError("Changed answer on identical prompt")
        changed += int(a.prompt != b.prompt)
        affected += int(a.answer != b.answer)
    return changed, affected


def routes(path: Path) -> list[str]:
    return [
        str(json.loads(line)["route"]) for line in (path / "routes.jsonl").read_text().splitlines()
    ]


def verify(root: Path, run: Run) -> None:
    info = validate(root, "ablation", run)
    a, b = root / run.old, root / run.name
    changed, affected = alignment(Snapshot.load(a), Snapshot.load(b), routes(a), routes(b))
    info.update(prompts_changed=changed, answers_changed=affected)
    write(root / "p17checks", run.name[3:], info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batches", nargs="+")
    tasks = parser.parse_args().batches
    root = Path("../runs")
    if tasks == ["verify"]:
        for run in [plans("ablation", "focused")[1], *controls("paired"), *controls("history")]:
            verify(root, run)
    else:
        set_all_seeds(1234)
        model = Meter.load(DATA / "gemma", "cuda:0")
        for task in tasks:
            for run in controls(task):
                evaluate(root, run, model)
