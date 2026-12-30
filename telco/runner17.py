import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from open_telco_rag.challenge.embedder import build_custom_embedder
from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.diagnose import Dataset
from telco.evidence11 import SplitSearch
from telco.evidence16 import Search
from telco.language14 import parse
from telco.monitor import Monitor, plot
from telco.ranking import Profile
from telco.reliability import Meter, records
from telco.replay import Replay
from telco.retrieval import Hardware, build_search
from telco.review import review
from telco.runner import DATA, Experiment
from telco.runner15 import Prefix, Run
from telco.semantic17 import Encoder, segments
from telco.seventeen import MODES, Policy
from telco.seventeen import Search as Extend
from telco.validation import describe, read


@dataclass(frozen=True)
class Logged:
    mode: str
    journal: Path
    encoder: Encoder

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        d = self.encoder.score(parse(q.question).stem, segments(hits))
        name, p = Policy(self.mode).choose(q, hits, cap, d)
        with self.journal.open("a") as out:
            event = {"id": q.id, "route": name, "visible": len(hits), **d.store()}
            print(json.dumps(event), file=out)
        return p


def plans(batch: str, mode: str) -> list[Run]:
    if batch == "dev":
        return [
            Run(bank, old, "p17dev" + label + m, m, True)
            for bank, old, label in (
                ("p14dev", "p14dev9", "free"),
                ("p10set/practice", "p10dev9", "quoted"),
            )
            for m in MODES
        ]
    if batch in {"free", "quoted"}:
        return [r for r in plans("dev", mode) if batch in r.name]
    if batch == "primary":
        return [Run("p17blind", "p17ref16", "p17ref17", mode)]
    if batch == "paired":
        return [Run("p17rewrite", "p17alt16", "p17alt17", mode)]
    if batch == "live":
        return [Run("p17blind", "", "p17live", mode)]
    if batch == "repeat":
        return [Run("p17blind", "p17ref17", "p17repeat", mode)]
    if batch == "official":
        return [Run("", "", "p17public", mode)]
    if batch == "ablation":
        return [
            Run("p17blind", "p17ref16", "p17matched", mode),
            Run("p17blind", "p17ref17", "p17stable", "stable"),
        ]
    if batch in {"history", "recent", "early"}:
        group = [
            Run(bank, "p16" + name, "p17" + name, mode)
            for bank, name in (
                ("p9set/natural", "prev9"),
                ("p10set/blind", "old120"),
                ("p10set/reserve", "old80"),
                ("p11set/blind", "prev11"),
                ("p12blind", "prev12"),
                ("p13blind", "prev13"),
                ("p14blind", "prev14"),
                ("p15blind", "prev15"),
            )
        ]
        group.append(Run("p16blind", "p16ref16", "p17prev16", mode))
        if batch == "early":
            return group[:5]
        if batch == "recent":
            return group[5:]
        return group
    raise ValueError(batch)


def choose(scores: dict[str, tuple[int, int, int]]) -> str:
    if set(scores) != set(MODES):
        raise ValueError("Missing mode")
    return max(("focused", "wide"), key=lambda k: (scores[k][0], scores[k][1], -scores[k][2]))


def selected(root: Path) -> str:
    return Policy(json.loads((root / "p17decision.json").read_text())["choice"]).mode


def decide(root: Path) -> None:
    scores: dict[str, tuple[int, int, int]] = {}
    reports = {}
    for run in plans("dev", "stable"):
        rows = read(Dataset.load(root / run.bank), root / run.name)
        summary = describe(rows)
        reports[run.name] = asdict(summary)
        a, b, c = scores.get(run.mode, (0, 0, 0))
        scores[run.mode] = (
            a + summary.correct,
            b + sum(x.correct and x.kind == "tf" for x in rows),
            c + summary.tokens,
        )
    decision = choose(scores)
    obj = {
        "choice": decision,
        "reports": reports,
        "totals": scores,
        "order": ["correct", "binary correct", "fewest tokens"],
        "ablation": "stable",
        "release": (
            "Require positive lower 95% score intervals over 13 and 16, "
            "no primary format loss or drop in paired robustness versus either, "
            "no regression on history versus 13, and identical replay and live outputs."
        ),
    }
    with (root / "p17decision.json").open("x") as stream:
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
            base = build_search(DATA, Hardware.select(1), reserve_generator=True)
            search = Search(
                SplitSearch(base, db, Profile.load(Path("benchmarks/tuning/profile.json")))
            )
        if run.trim:
            search = Prefix(search)
        if run.name in {"p17ref17", "p17alt17", "p17live", "p17public"}:
            search = Extend(search, db)
        encoder = Encoder(
            build_custom_embedder(str(DATA / "embed"), dimensions=1024)
            if run.old
            else base.embedder
        )
        builder = Logged(run.mode, out / "routes.jsonl", encoder)
        metrics = Experiment(search, model, builder).evaluate(src, out, None)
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
    p.add_argument("batches", nargs="+")
    root = Path("../runs")
    tasks = p.parse_args().batches
    if tasks == ["decide"]:
        decide(root)
    else:
        set_all_seeds(1234)
        model = Meter.load(DATA / "gemma", "cuda:0")
        for task in tasks:
            mode = "stable" if task in ("dev", "free", "quoted") else selected(root)
            for run in plans(task, mode):
                evaluate(root, run, model)
