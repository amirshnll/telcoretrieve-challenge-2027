import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.adaptive12 import body
from telco.attribution13 import Evidence
from telco.audit import audit
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.fifteen import Policy
from telco.monitor import Monitor, plot
from telco.oracle14 import oracle, passage
from telco.polarity import emit
from telco.reliability import Meter, records
from telco.replay import Replay
from telco.review import review
from telco.runner import DATA, Experiment
from telco.synthesis import Fact
from telco.validation import Result, compare
from telco.verify14 import details
from telco.verify15 import selected


def context(f: Fact, text: str) -> SearchResult:
    piece = passage(f, text)
    if not piece or count_tokens(piece) > 150:
        raise ValueError("Invalid source length")
    return SearchResult(piece, 0, {}, f.doc)


def gold(root: Path) -> Evidence:
    source = root / "p15blind"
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


def drift(rows: list[Result], fixed: list[Result], ideal: list[Result]) -> dict[str, int]:
    compare(rows, fixed)
    compare(rows, ideal)
    failures = [(a, b, c) for a, b, c in zip(rows, fixed, ideal, strict=True) if not a.correct]
    return {
        "wrong": len(failures),
        "rescued_by_instruction": sum(b.correct for _, b, _ in failures),
        "rescued_by_source": sum(not b.correct and c.correct for _, b, c in failures),
        "persistent": sum(not b.correct and not c.correct for _, b, c in failures),
        "persistent_generator": sum(
            a.outcome == "generator" and not b.correct and not c.correct for a, b, c in failures
        ),
    }


def evaluate(root: Path, model: Meter, ideal: bool) -> None:
    out = root / ("p15oracle" if ideal else "p15plain")
    bank = root / "p15blind"
    src = bank / "questions.csv"
    set_all_seeds(1234)
    if not ideal:
        audit(src, root / "p15ref15")
    search = gold(root) if ideal else Replay(DATABASE, root / "p15ref15/trace.jsonl", src)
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
    gold(root)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for ideal in (True, False):
        evaluate(root, model, ideal)
