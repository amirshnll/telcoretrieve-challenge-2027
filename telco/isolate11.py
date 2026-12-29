import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from open_telco_rag.challenge.questions import load_questions
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.balanced import prompt
from telco.candidates import Reference
from telco.denial import normalize
from telco.diagnose import DATABASE, Dataset
from telco.eleven import policy
from telco.generation import LabelGemma
from telco.monitor import Monitor, plot
from telco.polarity import QUOTED
from telco.reconcile import Snapshot, verify_prompt
from telco.review import review
from telco.runner import DATA, Builder, Experiment
from telco.scoped import Standard
from telco.tenth import select
from telco.trial11 import errors
from telco.validation import Result, compare, describe, intervals, read


def query(text: str) -> str:
    ref = Reference.parse(text)
    gaps: list[str] = [x for x in QUOTED.findall(ref.stem) if "____" in x]
    if len(gaps) != 1 or not ref.citation:
        raise ValueError("Incomplete diagnostic query")
    return gaps[0]


@dataclass(frozen=True)
class Fixed:
    store: dict[str, list[SearchResult]]

    def __call__(self, q: str) -> list[SearchResult]:
        if not self.store.get(q):
            raise ValueError("Missing query")
        return list(self.store[q])


def structure() -> dict[str, Builder]:
    return {"9": prompt, "10": select(42), "11": policy("neg"), "supplement": normalize}


def execute(folder: Path) -> None:
    source = folder / "questions.csv"
    set_all_seeds(1234)
    start = perf_counter()
    hits = {}
    for q in load_questions(source):
        ref = Reference.parse(q.question)
        if not ref.citation:
            raise ValueError("Missing document")
        hits[q.question] = Standard(DATABASE, ref.citation).sparse(query(q.question))[:5]
    fixed = Fixed(hits)
    setup = perf_counter() - start
    model = LabelGemma.load(DATA / "gemma", "cuda:0")
    results: dict[str, object] = {"retrieval_seconds": setup}
    records: dict[str, list[Result]] = {}
    for key, builder in structure().items():
        out = folder.parent / ("p11isolate" + key)
        out.mkdir()
        begin = perf_counter()
        with Monitor(out):
            stats = Experiment(fixed, model, builder).evaluate(source, out, None)
        stats.update(
            seconds=perf_counter() - begin,
            seed=1234,
            builder=key,
            retriever="FixedBM25",
            engine="LabelGemma",
        )
        (out / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
        rows = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
        plot(out, [x["tokens"] for x in rows], [x["generation_s"] for x in rows])
        review(folder, out)
        bank = Dataset.load(folder)
        for q, row in zip(bank.questions, Snapshot.load(out), strict=True):
            verify_prompt(q, row, builder)
            if row.ids != [x.doc_id for x in fixed(q.question)] or row.texts != [
                x.text for x in fixed(q.question)
            ]:
                raise ValueError("Different passages")
        cases = read(bank, out)
        records[key] = cases
        results[key] = {"summary": describe(cases), "binary": errors(cases)}
        print(key, describe(cases), flush=True)
    results["paired"] = compare(records["11"], records["supplement"])
    results["bootstrap95"] = intervals(records["11"], records["supplement"])
    with (folder.parent / "p11supplement.json").open("x") as stream:
        print(json.dumps(results, default=asdict, indent=2), file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    execute(parser.parse_args().folder)
