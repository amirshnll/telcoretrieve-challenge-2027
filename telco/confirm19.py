import argparse
import json
from dataclasses import replace
from pathlib import Path

from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit19 import Archive, choose_policy, paired_profile
from telco.candidate19 import Candidate
from telco.diagnose import Dataset
from telco.phase18 import absolute
from telco.precision19 import Precision, runset
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.runner import DATA
from telco.runner15 import Run
from telco.study19 import LABELS, Panel, stats, values
from telco.validation import compare
from telco.verify19 import alignment, inspect


def counts(panel: Panel) -> dict[str, int]:
    return {p: sum(x.correct for x in panel[p]) for p in LABELS}


def profile(panel: Panel) -> dict[str, int]:
    c = compare(panel["18a"], panel["19"])
    return {"gained": c.gained, "lost": c.lost, "changed": c.changed}


def integrity(gate: dict[str, object], scores: dict[str, int]) -> bool:
    if "passed" not in gate or set(scores) != set(LABELS):
        raise ValueError("Missing tests")
    return gate["passed"] is True and scores["19"] >= max(scores.values())


class Confirm(Archive):
    def runs(self, name: str) -> list[Run]:
        if name == "transfer":
            return [
                replace(
                    runset(name, self.strategy.mode)[0],
                    name=self.prefix + ("transfertrial" if self.prefix == "p19" else "transfer"),
                )
            ]
        if self.prefix == "c19":
            return runset(name, self.strategy.mode)
        return super().runs(name)

    def transfer(self) -> dict[str, object]:
        data = Dataset.load(self.root / "p19transfer")
        run = self.runs("transfer")[0]
        meta = inspect(self.root, run, data, self.strategy)
        panel = {}
        for p, k in zip(LABELS, ("extra19stable", "extra19align", run.name), strict=True):
            panel[p] = values(data, self.root / k)
            alignment(Snapshot.load(self.root / k), Snapshot.load(self.root / run.name))
        return {
            **stats(panel),
            "audit": meta,
            "topic": paired_profile(panel, [x.topic for x in panel["19"]]),
            "accuracy95": {p: absolute(panel[p]) for p in LABELS},
            "overview": profile(panel),
        }

    def process(self, name: str) -> None:
        if name == "transfer":
            self.save(name, self.transfer())
        else:
            super().process(name)


def archive(root: Path, key: str) -> Confirm:
    if key == "c19":
        mode = json.loads((root / "c19choice.json").read_text())["mode"]
        return Confirm(root, key, Precision(mode))
    return Confirm(root, key, choose_policy(root, key))


if __name__ == "__main__":
    root = Path("../runs")
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix")
    parser.add_argument("tasks", nargs="+")
    args = parser.parse_args()
    if args.prefix == "additional":
        set_all_seeds(1234)
        model = Meter.load(DATA / "gemma", "cuda:0")
        for key in args.tasks:
            trial = archive(root, key)
            Candidate(root, trial.strategy).evaluate(trial.runs("transfer")[0], model)
    else:
        trial = archive(root, args.prefix)
        for task in args.tasks:
            trial.process(task)
