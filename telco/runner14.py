import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.diagnose import Dataset
from telco.evidence11 import SplitSearch
from telco.fourteen import Policy, Search
from telco.measure12 import Run as Previous
from telco.measure12 import evaluate as previous
from telco.monitor import Monitor, plot
from telco.ranking import Profile
from telco.reliability import Meter, records
from telco.replay import Replay
from telco.retrieval import Hardware, build_search
from telco.review import review
from telco.runner import DATA, Experiment
from telco.runner13 import Run as Earlier
from telco.runner13 import evaluate as thirteen
from telco.validation import Summary, describe, read


@dataclass(frozen=True)
class Logged:
    mode: str
    journal: Path

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        selected = hits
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
    extend: bool = True


def choose(stats: dict[str, Summary]) -> str:
    if set(stats) != {"short", "focused"} or len({v.n for v in stats.values()}) != 1:
        raise ValueError("Missing or unequal development runs")
    return max(sorted(stats), key=lambda m: (stats[m].correct, stats[m].score))


def decide(root: Path) -> None:
    data = Dataset.load(root / "p14dev")
    candidates = {}
    for name in ("9", "matched", "short", "focused"):
        out = root / ("p14dev" + name)
        if name == "9":
            review(root / "p14dev", out)
        candidates[name] = describe(read(data, out))
    selected = choose({k: candidates[k] for k in ("short", "focused")})
    result = {
        "choice": selected,
        "candidates": candidates,
        "criterion": (
            "development correct then local score, matched is the no-expansion short control"
        ),
    }
    (root / "p14decision.json").write_text(json.dumps(result, default=asdict, indent=2) + "\n")
    print(result, flush=True)


def plans(batch: str, mode: str) -> list[Run]:
    if batch == "dev":
        return [
            Run("p14dev", "p14dev9", "p14dev" + m, m, m != "matched")
            for m in ("matched", "short", "focused")
        ]
    if batch == "primary":
        return [Run("p14blind", "", "p14ref14", mode)]
    if batch == "official":
        return [Run("", "", "p14public", mode)]
    if batch == "rewrite":
        return [Run("p14rewrite", "p14rewrite13", "p14rewrite14", mode)]
    if batch == "ablation":
        return [Run("p14blind", "p14ref11", "p14matched", mode, False)]
    if batch == "history":
        return [
            Run(bank, old, "p14" + name, mode)
            for bank, old, name in (
                ("p9set/natural", "p9natural9", "prev9"),
                ("p10set/blind", "p10oldblind", "old120"),
                ("p10set/reserve", "p10oldreserve", "old80"),
                ("p11set/blind", "p11blind11", "prev11"),
                ("p12blind", "p12ref11", "prev12"),
                ("p13blind", "p13ref11", "prev13"),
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
        if run.extend:
            search = Search(search, db)
        metrics = Experiment(search, model, Logged(run.mode, out / "routes.jsonl")).evaluate(
            src, out, None
        )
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
    p.add_argument("batch")
    a = p.parse_args()
    root = Path("../runs")
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    if a.batch == "twelve":
        previous(root, Previous("p14blind", "p14ref9", "p14ref12", "lean", True), model)
    elif a.batch == "thirteen":
        thirteen(root, Earlier("p14blind", "p14ref11", "p14ref13", "focus"), model)
    elif a.batch == "control":
        thirteen(root, Earlier("p14rewrite", "", "p14rewrite13", "focus"), model)
    else:
        mode = (
            "short"
            if a.batch == "dev"
            else json.loads((root / "p14decision.json").read_text())["choice"]
        )
        for run in plans(a.batch, mode):
            evaluate(root, run, model)
        if a.batch == "dev":
            decide(root)
