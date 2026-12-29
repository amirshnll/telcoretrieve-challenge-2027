import json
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
from telco.monitor import Monitor, plot
from telco.polarity import emit
from telco.reliability import Meter, records
from telco.replay import Replay
from telco.review import review
from telco.runner import DATA, Experiment
from telco.spans import parse
from telco.synthesis import Fact
from telco.thirteen import Policy


def passage(f: Fact, text: str) -> str:
    if f.evidence not in text:
        raise ValueError("Unknown observation")
    if f.kind == "field":
        for row in parse(text):
            if row.header and row.body.strip() == f.evidence.strip():
                return row.header + "\n" + f.evidence
        raise ValueError("Unknown column")
    return f.evidence


def oracle(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    text = "\n".join(h.text for h in hits)
    return emit(q, text, "Letter only." if q.options else "TRUE or FALSE?", cap)


def fixed(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    text = body(Policy("focus")(q, hits, 4096), q)
    return emit(q, text, "Letter only." if q.options else "TRUE or FALSE?", cap)


def gold(root: Path) -> Evidence:
    source = root / "p14blind"
    data = Dataset.load(source / "questions.csv")
    raw = [json.loads(line) for line in (source / "provenance.jsonl").read_text().splitlines()]
    bodies = Documents(DATABASE).read([r["doc"] for r in raw])
    lookup = {}
    for q, r, text in zip(data.questions, raw, bodies, strict=True):
        if q.id != r.pop("ID") or not text:
            raise ValueError("Bad evidence")
        f = Fact(**r)
        selected = passage(f, text)
        if count_tokens(selected) > 150:
            raise ValueError("Long control")
        lookup[q.question] = [SearchResult(selected, 0, {}, f.doc)]
    if len(lookup) != 200:
        raise ValueError("Incomplete oracle")
    return Evidence(lookup)


def evaluate(root: Path, model: Meter, ideal: bool) -> None:
    out = root / ("p14oracle" if ideal else "p14plain")
    bank = root / ("p14blind" if ideal else "p13blind")
    src = bank / "questions.csv"
    set_all_seeds(1234)
    if not ideal:
        audit(src, root / "p13ref13")
    search = gold(root) if ideal else Replay(DATABASE, root / "p13ref13/trace.jsonl", src)
    out.mkdir()
    model.journal = out / "confidence.jsonl"
    start = perf_counter()
    with Monitor(out):
        metrics = Experiment(search, model, oracle if ideal else fixed).evaluate(src, out, None)
    metrics.update(
        seconds=perf_counter() - start,
        seed=1234,
        engine="Meter",
        retriever="Diagnostic oracle" if ideal else "Phase thirteen replay",
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    lines = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    plot(out, [x["tokens"] for x in lines], [x["generation_s"] for x in lines])
    if len(records(out)) != len(lines):
        raise ValueError("Bad journal")
    print(review(bank, out), flush=True)


if __name__ == "__main__":
    root = Path("../runs")
    gold(root)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for ideal in (True, False):
        evaluate(root, model, ideal)
