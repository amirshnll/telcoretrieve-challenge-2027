import argparse
import csv
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from time import perf_counter

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.balanced import prompt
from telco.diagnose import Dataset
from telco.generation import LabelGemma
from telco.monitor import Monitor, plot
from telco.replay import Replay
from telco.review import review
from telco.runner import DATA, Builder, Experiment


def rotate(q: ChallengeQuestion, steps: int) -> ChallengeQuestion:
    if steps not in range(4):
        raise ValueError("Invalid rotation")
    if not q.options:
        return q
    values = list(q.options.values())
    if len(set(values)) != 4:
        raise ValueError("Need four distinct values")
    return ChallengeQuestion(
        q.id, q.question, dict(zip(q.options, values[steps:] + values[:steps], strict=True))
    )


def restore(q: ChallengeQuestion, rotated: ChallengeQuestion, answer: str) -> str:
    if (
        q.id != rotated.id
        or q.question != rotated.question
        or set(q.options.values()) != set(rotated.options.values())
    ):
        raise ValueError("Different tasks")
    if not q.options:
        return answer
    return next(str(k) for k, v in q.options.items() if v == rotated.options[answer])


def placement(builder: Builder) -> Builder:
    def moved(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        source = builder(q, hits, 4096)
        body, _, instruction = source.input_prompt.rpartition("\n")
        if (
            not instruction
            or not body
            or q.question not in body
            or any(v not in body for v in q.options.values())
        ):
            raise ValueError("Cannot isolate task")
        text = instruction + "\n" + body.rstrip("\n")
        n = count_tokens(text)
        if n > min(cap, 4096):
            raise ValueError("Excessive prompt")
        return Prompt([{"role": "user", "content": text}], text, n, source.n_passages)

    return moved


@dataclass(frozen=True)
class Prefix:
    inner: Callable[[str], list[SearchResult]]

    def __call__(self, q: str) -> list[SearchResult]:
        return self.inner(q)[:5]


def variant(data: Dataset, out: Path, steps: int) -> Path:
    bank = out / "variant"
    bank.mkdir()
    with (
        (bank / "questions.csv").open("x", newline="") as s,
        (bank / "answers.csv").open("x", newline="") as t,
    ):
        write, keys = csv.writer(s), csv.writer(t)
        write.writerow(["ID", "question", "options"])
        keys.writerow(["ID", "answer"])
        for q in data.questions:
            changed = rotate(q, steps)
            write.writerow([q.id, q.question, json.dumps(changed.options)])
            keys.writerow([q.id, restore(changed, q, data.labels[q.id])])
    copyfile(data.source.parent / "provenance.jsonl", bank / "provenance.jsonl")
    return bank


def replay(
    bank: Path,
    old: Path,
    out: Path,
    policy: Builder,
    steps: int = 0,
    move: bool = False,
    trim: bool = False,
) -> None:
    if (steps or move) and bank.name not in {"dev", "practice"}:
        raise ValueError("Development only")
    if steps and move:
        raise ValueError("Change one variable only")
    data = Dataset.load(bank)
    if (
        json.loads((old / "metrics.json").read_text())["questions_sha256"]
        != data.checksums["questions"]
    ):
        raise ValueError("Incompatible reference")
    audit(data.source, old)
    out.mkdir()
    source = variant(data, out, steps) if steps else bank
    set_all_seeds(1234)
    start = perf_counter()
    with Monitor(out):
        search = Replay(DATA / "db/chroma.sqlite3", old / "trace.jsonl", data.source)
        model = LabelGemma.load(DATA / "gemma", "cuda:0")
        builder = placement(policy) if move else policy
        metrics = Experiment(Prefix(search) if trim else search, model, builder).evaluate(
            source / "questions.csv", out, None
        )
    metrics.update(
        seconds=perf_counter() - start,
        source_run=old.name,
        retriever="Prefix" if trim else "Replay",
        engine="LabelGemma",
        builder=policy.__module__,
        rotation=steps,
        placement=int(move),
        seed=1234,
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    rows = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    plot(out, [row["tokens"] for row in rows], [row["generation_s"] for row in rows])
    print(review(source, out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--move", action="store_true")
    parser.add_argument("--trim", action="store_true")
    args = parser.parse_args()
    replay(args.bank, args.reference, args.out, prompt, args.steps, args.move, args.trim)
