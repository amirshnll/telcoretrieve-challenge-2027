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
from telco.evidence16 import Search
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
from telco.runner14 import Run as Fourteen
from telco.runner14 import evaluate as fourteen
from telco.runner15 import Prefix, Run
from telco.runner15 import evaluate as fifteen
from telco.sixteen import MODES, Policy
from telco.validation import describe, read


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


def plans(batch: str, mode: str) -> list[Run]:
    if batch == "dev":
        return [
            Run(bank, old, "p16dev" + label + m, m, True)
            for bank, old, label in (
                ("p14dev", "p14dev9", "free"),
                ("p10set/practice", "p10dev9", "quoted"),
            )
            for m in MODES
        ]
    if batch == "primary":
        return [Run("p16blind", "", "p16ref16", mode)]
    if batch == "official":
        return [Run("", "", "p16public", mode)]
    if batch == "paired":
        return [Run("p16rewrite", "", "p16alternate16", mode)]
    if batch == "matched":
        return [Run("p16blind", "p16ref11", "p16matched", mode)]
    if batch == "repeat":
        return [Run("p16blind", "p16ref16", "p16repeat", mode)]
    if batch == "history":
        return [
            Run(bank, old, "p16" + name, mode, trim)
            for bank, old, name, trim in (
                ("p9set/natural", "p9natural9", "prev9", True),
                ("p10set/blind", "p10oldblind", "old120", True),
                ("p10set/reserve", "p10oldreserve", "old80", True),
                ("p11set/blind", "p11blind11", "prev11", False),
                ("p12blind", "p12ref11", "prev12", False),
                ("p13blind", "p13ref11", "prev13", False),
                ("p14blind", "p14ref11", "prev14", False),
                ("p15blind", "p15ref11", "prev15", False),
            )
        ]
    raise ValueError(batch)


def choose(scores: dict[str, tuple[int, int, int]]) -> str:
    if set(scores) != set(MODES) - {"guard"}:
        raise ValueError("Incomplete candidates")
    return max(sorted(scores), key=lambda m: (scores[m][0], scores[m][1], -scores[m][2]))


def decide(root: Path) -> None:
    scores: dict[str, tuple[int, int, int]] = {}
    reports = {}
    for run in plans("dev", "guard"):
        rows = read(Dataset.load(root / run.bank), root / run.name)
        summary = describe(rows)
        reports[run.name] = asdict(summary)
        a, b, c = scores.get(run.mode, (0, 0, 0))
        scores[run.mode] = (
            a + summary.correct,
            b + sum(x.correct and x.kind == "tf" for x in rows),
            c + summary.tokens,
        )
    decision = choose({k: v for k, v in scores.items() if k != "guard"})
    obj = {
        "choice": decision,
        "reports": reports,
        "totals": scores,
        "order": ["correct", "binary correct", "fewest tokens"],
        "control": "guard",
        "release": (
            "require positive lower 95% score interval versus phases 13, 14, 15 and guard, no lower"
            " accuracy on either format, rewrite or historical sets and no fewer robust pairs"
            " versus 13"
        ),
    }
    with (root / "p16decision.json").open("x") as stream:
        stream.write(json.dumps(obj, indent=2) + "\n")
    print(decision, scores, flush=True)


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
            search = Search(
                SplitSearch(
                    build_search(DATA, Hardware.select(1), reserve_generator=True),
                    db,
                    Profile.load(Path("benchmarks/tuning/profile.json")),
                )
            )
        if run.trim:
            search = Prefix(search)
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
    p.add_argument("batch", nargs="+")
    root = Path("../runs")
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for batch in p.parse_args().batch:
        if batch == "twelve":
            previous(root, Previous("p16blind", "p16ref9", "p16ref12", "lean", True), model)
        elif batch in {"prior", "alternate"}:
            bank, ref = (
                ("p16blind", "p16ref") if batch == "prior" else ("p16rewrite", "p16alternate")
            )
            thirteen(root, Earlier(bank, ref + "11", ref + "13", "focus"), model)
            fourteen(root, Fourteen(bank, ref + "11", ref + "14", "short"), model)
            fifteen(root, Run(bank, ref + "11", ref + "15", "compact"), model)
            evaluate(root, Run(bank, ref + "11", ref + "guard", "guard"), model)
        else:
            mode = (
                "guard"
                if batch == "dev"
                else json.loads((root / "p16decision.json").read_text())["choice"]
            )
            for run in plans(batch, mode):
                evaluate(root, run, model)
            if batch == "dev":
                decide(root)
