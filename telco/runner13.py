import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.candidates import Reference
from telco.eleven import keep
from telco.evidence11 import SplitSearch
from telco.measure12 import Run as Previous
from telco.measure12 import evaluate as previous
from telco.monitor import Monitor, plot
from telco.ranking import Profile
from telco.reliability import Meter, records
from telco.replay import Replay
from telco.retrieval import Hardware, build_search
from telco.review import review
from telco.runner import DATA, Experiment
from telco.thirteen import Policy


@dataclass(frozen=True)
class Logged:
    mode: str
    journal: Path
    prefix: bool

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        selected = keep(Reference.parse(q.question).stem, hits) if self.prefix else hits
        name, p = Policy(self.mode).choose(q, selected, cap)
        with self.journal.open("a") as out:
            print(json.dumps({"id": q.id, "route": name, "visible": len(selected)}), file=out)
        return p


@dataclass(frozen=True)
class Run:
    bank: str
    old: str
    name: str
    mode: str
    prefix: bool = False


def chosen(root: Path) -> str:
    return Policy(json.loads((root / "p13decision.json").read_text())["choice"]).mode


def plans(batch: str, mode: str) -> list[Run]:
    if batch == "practice":
        return [
            Run("p10set/practice", "p10dev9", "p13dev" + m, m, True)
            for m in ("base", "source", "focus", "binary")
        ] + [
            Run("p11multi", "p11multi11", "p13dual", "focus"),
            Run("p11set/practice", "p11dev9", "p13verbs", "focus", True),
        ]
    if batch == "primary":
        return [Run("p13blind", "", "p13ref13", mode)]
    if batch == "official":
        return [Run("", "", "p13public", mode)]
    if batch == "history":
        return [
            Run(b, ref, "p13" + n, mode, prefix)
            for b, ref, n, prefix in (
                ("p9set/natural", "p9natural9", "prev9", True),
                ("p10set/blind", "p10oldblind", "old120", True),
                ("p10set/reserve", "p10oldreserve", "old80", True),
                ("p11set/blind", "p11blind11", "prev11", False),
                ("p12blind", "p12ref11", "prev12", False),
                ("p7pairs/rewrite", "p9rewrite", "rewrite", True),
                ("p10probes", "p10challenge9", "probes", True),
            )
        ]
    raise ValueError(batch)


def evaluate(root: Path, run: Run, model: Meter) -> None:
    bank = root / run.bank
    src = bank / "questions.csv" if run.bank else DATA / "Test.csv"
    out = root / run.name
    out.mkdir()
    db = DATA / "db/chroma.sqlite3"
    model.journal = out / "confidence.jsonl"
    start = perf_counter()
    set_all_seeds(1234)
    search: Callable[[str], list[SearchResult]]
    with Monitor(out):
        if run.old:
            audit(src, root / run.old)
            search = Replay(db, root / run.old / "trace.jsonl", src)
        else:
            search = SplitSearch(
                build_search(DATA, Hardware.select(1), reserve_generator=True),
                db,
                Profile.load(Path("benchmarks/tuning/profile.json")),
            )
        metrics = Experiment(
            search, model, Logged(run.mode, out / "routes.jsonl", run.prefix)
        ).evaluate(src, out, None)
    trace = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    tokens = [x["tokens"] for x in trace]
    times = [x["generation_s"] for x in trace]
    metrics.update(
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
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plot(out, tokens, times)
    if len(records(out)) != len(trace):
        raise ValueError("Invalid journal")
    print(run.name, review(bank, out) if run.bank else audit(src, out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("batch")
    a = p.parse_args()
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    if a.batch == "twelve":
        previous(a.root, Previous("p13blind", "", "p13ref12", "lean", True), model)
    else:
        for run in plans(a.batch, "focus" if a.batch == "practice" else chosen(a.root)):
            evaluate(a.root, run, model)
