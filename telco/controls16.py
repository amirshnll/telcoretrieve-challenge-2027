import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.adaptive12 import body
from telco.attribution13 import Evidence
from telco.audit import audit
from telco.controls15 import context, drift
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.monitor import Monitor, plot
from telco.oracle14 import oracle
from telco.polarity import emit
from telco.reliability import Meter, records
from telco.replay import Replay
from telco.review import review
from telco.runner import DATA, Experiment
from telco.sixteen import Policy
from telco.synthesis import Fact
from telco.validation import Result, compare
from telco.verify14 import details
from telco.verify16 import selected


def source_names(alternate: bool) -> tuple[str, str, str]:
    return (
        ("p16rewrite", "p16alternate16", "p16alt") if alternate else ("p16blind", "p16ref16", "p16")
    )


def diagnosis(rows: list[Result], fixed: list[Result], ideal: list[Result]) -> dict[str, int]:
    result = drift(rows, fixed, ideal)
    result["neutral_losses"] = compare(rows, fixed).lost
    result["source_losses"] = compare(fixed, ideal).lost
    return result


def gold(root: Path, alternate: bool) -> Evidence:
    source = root / source_names(alternate)[0]
    data = Dataset.load(source / "questions.csv")
    raw = [json.loads(line) for line in (source / "provenance.jsonl").read_text().splitlines()]
    bodies = Documents(DATABASE).read([r["doc"] for r in raw])
    lookup = {}
    for q, r, text in zip(data.questions, raw, bodies, strict=True):
        if q.id != r.pop("ID") or not text:
            raise ValueError("Bad evidence")
        lookup[q.question] = [context(Fact(**r), text)]
    if len(lookup) != 200:
        raise ValueError("Incomplete oracle")
    return Evidence(lookup)


@dataclass(frozen=True)
class Neutral:
    mode: str

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        source = body(Policy(self.mode)(q, hits, 4096), q)
        return emit(q, source, "Letter only." if q.options else "TRUE or FALSE?", cap)


def evaluate(root: Path, model: Meter, ideal: bool, alternate: bool) -> None:
    key, reference, prefix = source_names(alternate)
    out = root / (prefix + ("oracle" if ideal else "plain"))
    bank = root / key
    src = bank / "questions.csv"
    set_all_seeds(1234)
    if not ideal:
        audit(src, root / reference)
    search = (
        gold(root, alternate) if ideal else Replay(DATABASE, root / reference / "trace.jsonl", src)
    )
    out.mkdir()
    model.journal = out / "confidence.jsonl"
    start = perf_counter()
    builder = oracle if ideal else Neutral(selected(root))
    with Monitor(out):
        metrics = Experiment(search, model, builder).evaluate(src, out, None)
    metrics.update(
        seconds=perf_counter() - start,
        seed=1234,
        engine="Meter",
        retriever="Reference excerpt" if ideal else "Fixed candidate context",
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    lines = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    plot(out, [x["tokens"] for x in lines], [x["generation_s"] for x in lines])
    if len(records(out)) != len(lines):
        raise ValueError("Bad journal")
    print(review(bank, out), flush=True)
    details(root, out.name, Dataset.load(bank), builder)


if __name__ == "__main__":
    root = Path("../runs")
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--alternate", action="store_true")
    alt = bool(p.parse_args().alternate)
    gold(root, alt)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for ideal in (True, False):
        evaluate(root, model, ideal, alt)
