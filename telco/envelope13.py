import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.attribution13 import Evidence, neutral
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.monitor import Monitor, plot
from telco.reliability import Meter, records
from telco.review import review
from telco.runner import DATA, Experiment
from telco.spans import parse
from telco.synthesis import Fact
from telco.validation import compare, read


def framed(f: Fact, text: str) -> str:
    choices = set()
    for s in parse(text):
        if s.body != f.evidence or not s.header or not s.caption:
            continue
        if not f.stem.startswith(s.caption.strip("*# ") + ", "):
            continue
        body = f"{s.caption}\n{s.header}\n{s.body}"
        if count_tokens(body) <= 150:
            choices.add(body)
    if len(choices) != 1:
        raise ValueError("Incomplete header or ambiguous source")
    return next(iter(choices))


def transition(a: bool, b: bool) -> str:
    return ("both" if b else "lost") if a else ("gained" if b else "neither")


def sample(root: Path, folder: Path) -> Evidence:
    source = root / "p12blind"
    data = Dataset.load(source)
    raw = [json.loads(line) for line in (source / "provenance.jsonl").read_text().splitlines()]
    bodies = Documents(DATABASE).read([r["doc"] for r in raw])
    lookup = {}
    folder.mkdir()
    with (
        (folder / "questions.csv").open("x", newline="") as src,
        (folder / "answers.csv").open("x", newline="") as ans,
        (folder / "provenance.jsonl").open("x") as prov,
    ):
        questions = csv.writer(src)
        answers = csv.writer(ans)
        questions.writerow(["ID", "question", "options"])
        answers.writerow(["ID", "answer"])
        for q, r, body in zip(data.questions, raw, bodies, strict=True):
            if r["kind"] != "field":
                continue
            print(json.dumps(r), file=prov)
            if r.pop("ID") != q.id or not body:
                raise ValueError("Invalid source")
            f = Fact(**r)
            lookup[q.question] = [SearchResult(framed(f, body), 0, {}, f.doc)]
            questions.writerow([q.id, q.question, json.dumps(q.options)])
            answers.writerow([q.id, data.labels[q.id]])
    if len(lookup) != 50:
        raise ValueError("Incomplete historical group")
    return Evidence(lookup)


def evaluate(root: Path) -> None:
    bank = root / "p13fields"
    lookup = sample(root, bank)
    folder = root / "p13headers"
    folder.mkdir()
    start = perf_counter()
    set_all_seeds(1234)
    with Monitor(folder):
        model = Meter.load(DATA / "gemma", "cuda:0")
        model.journal = folder / "confidence.jsonl"
        metrics = Experiment(lookup, model, neutral).evaluate(bank / "questions.csv", folder, None)
    metrics.update(
        seconds=perf_counter() - start,
        seed=1234,
        engine="Meter",
        retriever="Diagnostic table context",
    )
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    lines = [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]
    plot(folder, [x["tokens"] for x in lines], [x["generation_s"] for x in lines])
    if len(records(folder)) != len(lines):
        raise ValueError("Invalid journal")
    review(bank, folder)
    source = Dataset.load(root / "p12blind")
    old = [x for x in read(source, root / "p13oracle") if x.topic == "field"]
    current = read(Dataset.load(bank), folder)
    baseline = [x for x in read(source, root / "p12ref12") if x.topic == "field"]
    compare(baseline, current)
    result = compare(old, current)
    changes = Counter(transition(a.correct, b.correct) for a, b in zip(old, current, strict=True))
    summary = {
        "row_correct": result.old.correct,
        "with_header_correct": result.new.correct,
        "transitions": changes,
        "n": result.new.n,
        "p_exact_exploratory": result.p_exact,
        "original_generator_errors_fixed": sum(
            b.correct and a.outcome == "generator" for a, b in zip(baseline, current, strict=True)
        ),
    }
    print(summary)
    (root / "p13headers.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    evaluate(p.parse_args().root)
