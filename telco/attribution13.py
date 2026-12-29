import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.monitor import Monitor, plot
from telco.polarity import emit
from telco.reconcile import Snapshot
from telco.reliability import Meter, records
from telco.review import review
from telco.runner import DATA, Experiment
from telco.runner13 import Run, chosen, evaluate
from telco.validation import Result, compare, describe, read


@dataclass(frozen=True)
class Evidence:
    by_query: dict[str, list[SearchResult]]

    def __call__(self, q: str) -> list[SearchResult]:
        if q not in self.by_query:
            raise ValueError("Missing query")
        return self.by_query[q]


def neutral(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    if len(hits) != 1:
        raise ValueError("Expected one passage")
    return emit(q, hits[0].text, "Letter only." if q.options else "TRUE or FALSE?", cap)


def persistence(groups: list[list[Result]]) -> set[str]:
    first = groups[0]
    for g in groups:
        compare(first, g)
    return {
        row[0].key
        for row in zip(*groups, strict=True)
        if row[0].outcome == "generator" and all(not x.correct for x in row)
    }


def contexts(root: Path, oracle: bool) -> Evidence:
    source = root / "p12blind"
    data = Dataset.load(source / "questions.csv")
    raw = [json.loads(line) for line in (source / "provenance.jsonl").read_text().splitlines()]
    bodies = Documents(DATABASE).read([r["doc"] for r in raw])
    lookup = {}
    for q, r, body, s in zip(
        data.questions, raw, bodies, Snapshot.load(root / "p12ref12"), strict=True
    ):
        if q.id != r["ID"] or q.id != s.key or not body or r["evidence"] not in body:
            raise ValueError("Unverified source")
        if oracle:
            hits = [SearchResult(r["evidence"], 0, {}, r["doc"])]
        else:
            hits = [SearchResult(t, 0, {}, k) for t, k in zip(s.texts, s.ids, strict=True)]
        lookup[q.question] = hits
    return Evidence(lookup)


def plain(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    from telco.adaptive12 import body
    from telco.complement12 import Specialist

    text = body(Specialist("lean")(q, hits, cap), q)
    return neutral(q, [SearchResult(text, 0, {}, hits[0].doc_id)], cap)


def control(root: Path, oracle: bool, model: Meter) -> None:
    out = root / ("p13oracle" if oracle else "p13plain")
    out.mkdir()
    bank = root / "p12blind"
    start = perf_counter()
    model.journal = out / "confidence.jsonl"
    set_all_seeds(1234)
    with Monitor(out):
        metrics = Experiment(contexts(root, oracle), model, neutral if oracle else plain).evaluate(
            bank / "questions.csv", out, None
        )
    metrics.update(
        seconds=perf_counter() - start,
        seed=1234,
        engine="Meter",
        retriever="Diagnostic oracle" if oracle else "Fixed phase twelve context",
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    lines = [json.loads(json_line) for json_line in (out / "trace.jsonl").read_text().splitlines()]
    plot(out, [x["tokens"] for x in lines], [x["generation_s"] for x in lines])
    if len(records(out)) != len(lines):
        raise ValueError("Bad journal")
    print(review(bank, out), flush=True)


def report(root: Path) -> None:
    data = Dataset.load(root / "p12blind")
    runs = ["p12ref12", "p13matched", "p13plain", "p13oracle"]
    groups = [read(data, root / name) for name in runs]
    persistent = persistence(groups)
    labels = json.loads((root / "p12blind/strata.json").read_text())
    rates = records(root / "p12ref12")
    errors = [x.key for x in groups[0] if x.outcome == "generator"]
    if len(errors) != 48:
        raise ValueError("Wrong historical panel")
    details: Counter[str] = Counter()
    by_topic: dict[str, Counter[str]] = {}
    with (root / "p13errors.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["key", "topic", "type", "truth", "initial_confidence", *runs, "persistent"]
        )
        for items, k, r in zip(zip(*groups, strict=True), labels, rates, strict=True):
            x = items[0]
            if x.key not in errors:
                continue
            category = by_topic.setdefault(k, Counter())
            category["errors"] += 1
            category["persistent"] += int(x.key in persistent)
            details[x.kind] += 1
            details["high"] += int(r.probability >= 0.9)
            details["fn"] += int(x.truth == "TRUE")
            details["fp"] += int(x.truth == "FALSE")
            for name, item in zip(runs, items, strict=True):
                details["fixed_" + name] += int(item.correct)
            writer.writerow(
                [
                    x.key,
                    k,
                    x.kind,
                    x.truth,
                    r.probability,
                    *[i.answer for i in items],
                    int(x.key in persistent),
                ]
            )
    summary = {
        "generator_errors": len(errors),
        "all_arms_wrong": len(persistent),
        "counts": details,
        "strata": by_topic,
        "full_panel": {name: describe(rows) for name, rows in zip(runs, groups, strict=True)},
        "neutral_vs_oracle": compare(groups[2], groups[3]),
        "matched_vs_twelve": compare(groups[0], groups[1]),
    }
    print(details, len(persistent))
    (root / "p13attribution.json").write_text(json.dumps(summary, default=asdict, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["matched", "plain", "oracle", "report"])
    a = p.parse_args()
    if a.stage == "report":
        report(a.root)
    else:
        set_all_seeds(1234)
        model = Meter.load(DATA / "gemma", "cuda:0")
        if a.stage == "matched":
            evaluate(a.root, Run("p12blind", "p12ref12", "p13matched", chosen(a.root)), model)
        else:
            control(a.root, a.stage == "oracle", model)
