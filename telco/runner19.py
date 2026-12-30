import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.diagnose import DATABASE
from telco.evidence11 import SplitSearch
from telco.evidence16 import Search
from telco.guard19 import advanced, policy
from telco.monitor import Monitor, plot
from telco.nineteen import MODES, Policy
from telco.ranking import Profile
from telco.reliability import Meter, records
from telco.replay import Replay
from telco.retrieval import Hardware, build_search
from telco.review import review
from telco.runner import DATA, Experiment
from telco.runner15 import Run
from telco.runner18 import evaluate as previous
from telco.runner18 import plans
from telco.seventeen import Search as Extend

DEV = (("p16blind", "a18prev16"), ("p18confirm/p18blind", "p18confirm/p18ref18"))


def control(name: str) -> tuple[Run, Run]:
    if name not in ("main", "alt"):
        raise ValueError("Missing control")
    a, b = plans(name, "align")
    return replace(a, old=""), b


def experiments(name: str, mode: str) -> list[Run]:
    if name in ("one", "two", "three", "four"):
        i = int(name in ("two", "four"))
        return [
            Run(*DEV[i], "p19dev" + str(i) + m, m)
            for m in (advanced if name in ("three", "four") else MODES)
        ]
    if name in ("main", "alt"):
        r = control(name)[1]
        return [Run("p19/" + r.bank, "p19/" + r.name, "p19" + name, mode)]
    if name in ("official", "repeat", "live"):
        bank = "p19/p18blind" if name == "live" else ""
        return [Run(bank, "p19official" if name == "repeat" else "", "p19" + name, mode)]
    if name == "history":
        return [
            Run(r.bank, "a18" + r.name[3:], "p19" + r.name[3:], mode)
            for r in plans("history", "align")
        ]
    if name == "legacy":
        return [
            Run("p18blind", "p18ref18align", "p19legacy", mode),
            Run("p18confirm/p18rewrite", "p18confirm/p18alt18", "p19legacyalt", mode),
        ]
    raise ValueError("Unknown group")


@dataclass(frozen=True)
class Logged:
    policy: Policy
    path: Path

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        name, p = self.policy.choose(q, hits, cap)
        with self.path.open("a") as out:
            print(json.dumps({"id": q.id, "route": name, "visible": len(hits)}), file=out)
        return p


def evaluate(root: Path, run: Run, model: Meter) -> None:
    src = root / run.bank / "questions.csv" if run.bank else DATA / "Test.csv"
    out = root / run.name
    out.mkdir()
    model.journal = out / "confidence.jsonl"
    start = perf_counter()
    set_all_seeds(1234)
    search: Callable[[str], list[SearchResult]]
    with Monitor(out):
        if run.old:
            audit(src, root / run.old)
            search = Replay(DATABASE, root / run.old / "trace.jsonl", src)
        else:
            base = build_search(DATA, Hardware.select(1), reserve_generator=True)
            profile = Profile.load(Path("benchmarks/tuning/profile.json"))
            search = Extend(Search(SplitSearch(base, DATABASE, profile)), DATABASE)
        builder = Logged(policy(run.mode), out / "routes.jsonl")
        stats = Experiment(search, model, builder).evaluate(src, out, None)
    trace = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    tokens = [x["tokens"] for x in trace]
    times = [x["generation_s"] for x in trace]
    stats.update(
        seconds=perf_counter() - start,
        seed=1234,
        engine="Meter",
        retriever=type(search).__name__,
        source_run=run.old,
        mode=run.mode,
        generation_s=sum(times),
        retrieval_s=sum(x["search_s"] for x in trace),
        max_tokens=max(tokens),
    )
    (out / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    plot(out, tokens, times)
    if len(records(out)) != len(trace):
        raise ValueError("Missing confidences")
    audit_info = audit(src, out)
    (out / "audit.json").write_text(json.dumps(audit_info, indent=2) + "\n")
    if run.bank:
        review(root / run.bank, out)
    print(run.name, audit_info["calls"], audit_info["tokens"], flush=True)


if __name__ == "__main__":
    root = Path("../runs")
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="+")
    tasks = parser.parse_args().tasks
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for task in tasks:
        if task.startswith("control-"):
            for r in control(task.removeprefix("control-")):
                previous(root / "p19", r, model)
        else:
            choice = (
                MODES[0]
                if task in ("one", "two", "three", "four")
                else json.loads((root / "p19choice.json").read_text())["mode"]
            )
            for run in experiments(task, choice):
                evaluate(root, run, model)
