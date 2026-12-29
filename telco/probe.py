import argparse
import json
from pathlib import Path
from time import perf_counter

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.diagnose import Dataset
from telco.eighth import prompt, render
from telco.generation import LabelGemma
from telco.monitor import Monitor, plot
from telco.replay import Replay
from telco.review import review
from telco.runner import DATA, Builder, Experiment


class ReferenceProbe:
    def __init__(self, data: Dataset) -> None:
        if data.source.parent.name not in {"dev", "practice"}:
            raise ValueError("Reference experiment is restricted to development")
        self.sources = {q.question: data.references[q.id] for q in data.questions}
        if len(self.sources) != len(data.questions):
            raise ValueError("Nonunique question")

    def __call__(self, question: str) -> list[SearchResult]:
        if question not in self.sources:
            raise ValueError("Different question")
        fact = self.sources[question]
        return [SearchResult(fact.text, 0, {}, fact.doc)]


def prior_prompt(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    return render(q, "\n".join(h.text for h in hits), cap)


def experiment(data: Path, out: Path, previous: Path | None, policy: Builder = prompt) -> None:
    dataset = Dataset.load(data)
    if data.name not in {"practice", "dev"}:
        raise ValueError("Use a development set")
    if (
        previous
        and json.loads((previous / "metrics.json").read_text())["questions_sha256"]
        != dataset.checksums["questions"]
    ):
        raise ValueError("Incompatible replay")
    search = (
        Replay(DATA / "db/chroma.sqlite3", previous / "trace.jsonl", dataset.source)
        if previous
        else ReferenceProbe(dataset)
    )
    builder = policy if previous else prior_prompt
    set_all_seeds(1234)
    start = perf_counter()
    out.mkdir()
    with Monitor(out):
        model = LabelGemma.load(DATA / "gemma", "cuda:0")
        report = Experiment(search, model, builder).evaluate(dataset.source, out, None)
    report.update(
        seconds=perf_counter() - start,
        engine="LabelGemma",
        retriever=type(search).__name__,
        seed=1234,
        builder=builder.__name__,
        source_run=previous.name if previous else None,
    )
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    rows = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    plot(out, [r["tokens"] for r in rows], [r["generation_s"] for r in rows])
    print(review(data, out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    experiment(args.data, args.out, args.previous)
