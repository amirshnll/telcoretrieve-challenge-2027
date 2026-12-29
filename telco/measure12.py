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

from telco.adaptive12 import Router
from telco.audit import audit
from telco.complement12 import Specialist, Supplement
from telco.monitor import Monitor, plot
from telco.ninth import Assisted
from telco.ranking import Profile
from telco.reliability import Meter, records
from telco.replay import Replay
from telco.retrieval import Hardware, build_search
from telco.review import review
from telco.runner import DATA, Experiment


@dataclass(frozen=True)
class Logged:
    mode: str
    journal: Path
    enhanced: bool = False

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        name, p = (Specialist if self.enhanced else Router)(self.mode).choose(q, hits, cap)
        with self.journal.open("a") as out:
            print(json.dumps({"id": q.id, "route": name}), file=out)
        return p


@dataclass(frozen=True)
class Run:
    bank: str
    old: str
    name: str
    mode: str
    enhanced: bool = False


def locked(root: Path) -> str:
    return Router(json.loads((root / "p12decision.json").read_text())["choice"]).mode


def runs(batch: str, mode: str, enhanced: bool = False) -> list[Run]:
    if batch == "practice":
        return [
            Run("p10set/practice", "p10dev9", "p12dev" + m, m) for m in ("guard", "safe", "lean")
        ] + [
            Run("p11set/practice", "p11dev9", "p12verbs", "guard"),
            Run("p11multi", "p11multi9", "p12multi", "guard"),
        ]
    if batch == "refine":
        return [
            Run("p11multi", "p11multi9", "p12aligned", "guard", True),
            Run("p11set/practice", "p11dev9", "p12completed", "guard", True),
        ]
    if batch == "transfer":
        return [
            Run(b, ref, "p12" + n, mode, enhanced)
            for b, ref, n in (
                ("p10set/blind", "p10oldblind", "old120"),
                ("p10set/reserve", "p10oldreserve", "old80"),
                ("p9set/natural", "p9natural9", "prev9"),
                ("p11set/blind", "p11blind9", "prev11"),
                ("p10probes", "p10challenge9", "probes"),
                ("p7pairs/rewrite", "p9rewrite", "rewrite"),
            )
        ]
    if batch == "primary":
        return [Run("p12blind", "", "p12ref12", mode, enhanced)]
    if batch == "official":
        return [Run("", "", "p12public", mode, enhanced)]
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
            search = Assisted(
                build_search(DATA, Hardware.select(1), reserve_generator=True),
                db,
                Profile.load(Path("benchmarks/tuning/profile.json")),
            )
        if run.enhanced:
            search = Supplement(search, db)
        metrics = Experiment(
            search, model, Logged(run.mode, out / "routes.jsonl", run.enhanced)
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
    dev = a.batch in {"practice", "refine"}
    jobs = runs(
        a.batch,
        "guard" if dev else locked(a.root),
        False if dev else json.loads((a.root / "p12decision.json").read_text())["enhanced"],
    )
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for run in jobs:
        evaluate(a.root, run, model)
