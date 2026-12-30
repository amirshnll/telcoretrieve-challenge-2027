import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.diagnose import DATABASE, Dataset
from telco.evidence11 import SplitSearch
from telco.evidence16 import Search
from telco.monitor import Monitor, plot
from telco.nineteen import Policy
from telco.ranking import Profile
from telco.reconcile import Snapshot
from telco.reliability import Meter, records
from telco.replay import Replay
from telco.reserve19 import Balanced, plan, select
from telco.retrieval import Hardware, build_search
from telco.review import review
from telco.runner import DATA, Experiment
from telco.runner15 import Run
from telco.runner19 import Logged
from telco.seventeen import Search as Extend
from telco.study19 import LABELS, Panel, references, stats, values
from telco.verify19 import alignment, inspect


def verify_choice(mode: str, data: dict[str, dict[str, int]]) -> str:
    if select({k: (v["public_tokens"], v["dev_clip"]) for k, v in data.items()}) != mode:
        raise ValueError("Different selection")
    return mode


@dataclass(frozen=True)
class Candidate:
    root: Path
    strategy: Policy

    def reference(self, run: Run) -> str:
        return references(replace(run, name="p19" + run.name[3:]))[0]

    def search(self, run: Run, src: Path) -> Callable[[str], list[SearchResult]]:
        if run.old:
            audit(src, self.root / run.old)
            return Replay(DATABASE, self.root / run.old / "trace.jsonl", src)
        base = build_search(DATA, Hardware.select(1), reserve_generator=True)
        profile = Profile.load(Path("benchmarks/tuning/profile.json"))
        return Extend(Search(SplitSearch(base, DATABASE, profile)), DATABASE)

    def evaluate(self, run: Run, model: Meter) -> None:
        out = self.root / run.name
        out.mkdir()
        src = self.root / run.bank / "questions.csv" if run.bank else DATA / "Test.csv"
        model.journal = out / "confidence.jsonl"
        set_all_seeds(1234)
        start = perf_counter()
        with Monitor(out):
            search = self.search(run, src)
            builder = Logged(self.strategy, out / "routes.jsonl")
            info = Experiment(search, model, builder).evaluate(src, out, None)
        trace = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
        times = [x["generation_s"] for x in trace]
        tokens = [x["tokens"] for x in trace]
        info.update(
            seconds=perf_counter() - start,
            source_run=run.old,
            mode=run.mode,
            seed=1234,
            engine="Meter",
            retriever=type(search).__name__,
            generation_s=sum(times),
            retrieval_s=sum(x["search_s"] for x in trace),
            max_tokens=max(tokens),
        )
        (out / "metrics.json").write_text(json.dumps(info, indent=2) + "\n")
        plot(out, tokens, times)
        checked = audit(src, out)
        if len(records(out)) != checked["calls"]:
            raise ValueError("Journal mismatch")
        (out / "audit.json").write_text(json.dumps(checked, indent=2) + "\n")
        if run.bank:
            review(self.root / run.bank, out)
        print(run.name, checked["calls"], checked["tokens"], flush=True)

    def check(self, run: Run) -> tuple[Panel, dict[str, object]]:
        data = Dataset.load(self.root / run.bank)
        meta = inspect(self.root, run, data, self.strategy)
        snapshots = Snapshot.load(self.root / run.name)
        panel = {}
        for label, name in zip(LABELS, (self.reference(run), run.old, run.name), strict=True):
            audit(data.source, self.root / name)
            if label != "19":
                alignment(Snapshot.load(self.root / name), snapshots)
            panel[label] = values(data, self.root / name)
        return panel, {**stats(panel), "audit": meta}


if __name__ == "__main__":
    root = Path("../runs")
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="+")
    tasks = parser.parse_args().tasks
    info = json.loads((root / "b19choice.json").read_text())
    mode = verify_choice(info["mode"], info["screen"])
    evaluator = Candidate(root, Balanced(mode))
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for group in tasks:
        for run in plan(group, mode):
            evaluator.evaluate(run, model)
