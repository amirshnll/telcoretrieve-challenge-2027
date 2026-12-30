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
from telco.audit16 import stability
from telco.diagnose import DATABASE, Dataset
from telco.eighteen import MODES, Policy
from telco.evidence11 import SplitSearch
from telco.evidence16 import Search
from telco.monitor import Monitor, plot
from telco.ranking import Profile
from telco.reliability import Meter, records
from telco.replay import Replay
from telco.retrieval import Hardware, build_search
from telco.review import review
from telco.runner import DATA, Experiment
from telco.runner15 import Run
from telco.runner17 import plans as previous
from telco.seventeen import Search as Extend
from telco.validation import read

Scores = dict[str, tuple[int, int, int, int]]


def plans(batch: str, mode: str) -> list[Run]:
    if batch == "dev":
        return plans("first", mode) + plans("second", mode)
    if batch in {"first", "second"}:
        primary = batch == "first"
        return [
            Run(
                "p17blind" if primary else "p17rewrite",
                "p17stable" if primary else "p17controlalt17",
                "p18" + batch + m,
                m,
            )
            for m in MODES
        ]
    if batch in {"main", "alt"}:
        prefix, bank = ("p18ref", "p18blind") if batch == "main" else ("p18alt", "p18rewrite")
        return [
            Run(bank, prefix + "16", prefix + "17s", "stable"),
            Run(bank, prefix + "17s", prefix + "18", mode),
        ]
    if batch in {"recent", "early", "history"}:
        return [
            Run(r.bank, "p17control" + r.name[3:], "p18" + r.name[3:], mode)
            for r in previous(batch, "focused")
        ]
    if batch == "live":
        return [Run("p18blind", "", "p18live", mode)]
    if batch == "repeat":
        return [Run("p18blind", "p18ref18", "p18repeat", mode)]
    if batch == "official":
        return [Run("", "", "p18public", mode)]
    if batch == "control":
        return [Run("", "p18public", "p18public17s", "stable")]
    raise ValueError("Invalid batch")


def choose(scores: Scores) -> str:
    if set(scores) != set(MODES) or not all(
        0 <= a <= 400 and 0 <= b <= 200 and 0 <= c <= 200 and b <= a and 2 * c <= a and t > 0
        for a, b, c, t in scores.values()
    ):
        raise ValueError("Invalid development results")
    return max(MODES, key=lambda m: (*scores[m][:3], -scores[m][3]))


def freeze(root: Path, scores: Scores) -> None:
    selected = choose(scores)
    with (root / "p18decision.json").open("x") as f:
        json.dump(
            {
                "mode": selected,
                "scores": scores,
                "order": ["total correct", "binary correct", "both correct", "fewest tokens"],
                "release": [
                    "primary accuracy strictly above 90 percent",
                    "positive lower family bootstrap score bounds against both baselines",
                    "no primary format loss against either baseline",
                    "no loss of paired robustness against either baseline",
                    "no aggregate historical accuracy loss against either baseline",
                    "identical repeat and live outputs",
                ],
            },
            f,
            indent=2,
        )
        f.write("\n")


def selected(root: Path) -> str:
    item = json.loads((root / "p18decision.json").read_text())
    mode = choose(item["scores"])
    if item["mode"] != mode:
        raise ValueError("Changed choice")
    return mode


def decide(root: Path) -> None:
    scores = {}
    for x, y in zip(plans("first", ""), plans("second", ""), strict=True):
        a, b = [read(Dataset.load(root / v.bank), root / v.name) for v in (x, y)]
        if len(a) != 200:
            raise ValueError("Incomplete development")
        scores[x.mode] = (
            sum(i.correct for i in a + b),
            sum(i.correct and i.kind == "tf" for i in a + b),
            stability(a, b)["both_correct"],
            sum(i.tokens for i in a + b),
        )
    freeze(root, scores)
    print(selected(root), scores)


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
    bank = root / run.bank
    src = bank / "questions.csv" if run.bank else DATA / "Test.csv"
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
            if run.name in {"p18ref17s", "p18alt17s"}:
                search = Extend(search, DATABASE)
        else:
            base = build_search(DATA, Hardware.select(1), reserve_generator=True)
            profile = Profile.load(Path("benchmarks/tuning/profile.json"))
            search = Extend(Search(SplitSearch(base, DATABASE, profile)), DATABASE)
        builder = Logged(Policy(run.mode), out / "routes.jsonl")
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
        raise ValueError("Missing confidences")
    stats = review(bank, out) if run.bank else audit(src, out)
    if not run.bank:
        (out / "audit.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(run.name, stats["calls"], stats["tokens"], flush=True)


if __name__ == "__main__":
    root = Path("../runs")
    parser = argparse.ArgumentParser()
    parser.add_argument("batches", nargs="+")
    tasks = parser.parse_args().batches
    if tasks == ["decide"]:
        decide(root)
    else:
        set_all_seeds(1234)
        model = Meter.load(DATA / "gemma", "cuda:0")
        for task in tasks:
            mode = "stable" if task in ("dev", "first", "second") else selected(root)
            for run in plans(task, mode):
                evaluate(root, run, model)
