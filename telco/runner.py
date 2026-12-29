import argparse
import csv
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
from open_telco_rag.challenge.check import check_submission
from open_telco_rag.challenge.export import HEADER, csv_writer
from open_telco_rag.challenge.prompt import Prompt, build_prompt
from open_telco_rag.challenge.questions import ChallengeQuestion, load_questions
from open_telco_rag.challenge.score import score_submission
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.adaptive import lean_prompt, precise_prompt
from telco.budget import compression as budget_builder
from telco.budget import guarded
from telco.compression import compact_prompt, packed_prompt
from telco.focus import direct_prompt, focused_prompt, grounded_prompt, trimmed_prompt
from telco.generation import Gemma, Generator, LabelGemma, OneCall
from telco.monitor import Monitor, plot
from telco.ranking import Profile, RankedSearch
from telco.retrieval import Hardware, HybridSearch, build_search
from telco.scoped import ScopedSearch
from telco.selection import policy
from telco.structure import structured
from telco.sweep import Pool
from telco.tabular import tabular_prompt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data"
Report = dict[str, int | float | str | None]
Builder = Callable[[ChallengeQuestion, list[SearchResult], int], Prompt]


def validation(folder: Path) -> tuple[Path, Path]:
    source, labels = folder / "validation.csv", folder / "answers.csv"
    with source.open("x", newline="") as src, labels.open("x", newline="") as ref:
        questions, answers = csv.writer(src), csv.writer(ref)
        questions.writerow(["ID", "question", "options"])
        answers.writerow(["ID", "answer"])
        for key, text, options, label in json.loads((ROOT / "validation.json").read_text()):
            questions.writerow([key, text, json.dumps(options)])
            answers.writerow([key, label])
    return source, labels


def metrics(source: Path, out: Path, labels: Path | None) -> Report:
    checked = check_submission(out, source)
    if not checked.ok:
        raise ValueError(checked.issues)
    n = checked.n_rows
    tokens = checked.total_prompt_tokens
    report: Report = {
        "count": n,
        "tokens": tokens,
        "mean_tokens": tokens / n,
        "accuracy": None,
        "overall": None,
        "token_efficiency": 100 * 850 * n / (850 * n + tokens),
        "questions_sha256": sha256(source.read_bytes()).hexdigest(),
    }
    if labels is not None:
        score = score_submission(out, labels)
        report.update(
            accuracy=score.accuracy, overall=score.overall, token_efficiency=score.token_efficiency
        )
    return report


@dataclass(frozen=True)
class Experiment:
    search: Callable[[str], list[SearchResult]]
    generator: Generator
    builder: Builder

    def _retrieve(self, q: ChallengeQuestion) -> tuple[list[SearchResult], float]:
        start = perf_counter()
        hits = self.search(q.question)
        return hits, perf_counter() - start

    def evaluate(self, source: Path, folder: Path, labels: Path | None) -> Report:
        questions = load_questions(source)
        journal = folder / "calls"
        journal.mkdir()
        once = OneCall(self.generator, journal)
        out = folder / "submission.csv"
        partial = folder / "submission.partial"
        empty = 0
        with (
            ThreadPoolExecutor(max_workers=1) as pool,
            partial.open("x", newline="") as file,
            (folder / "trace.jsonl").open("x") as trace,
        ):
            writer = csv_writer(file)
            writer.writerow(HEADER)
            pending = pool.submit(self._retrieve, questions[0])
            for i, question in enumerate(questions):
                hits, search_time = pending.result()
                if i + 1 < len(questions):
                    pending = pool.submit(self._retrieve, questions[i + 1])
                retrieved_ids = [hit.doc_id for hit in hits]
                retrieved_texts = [hit.text for hit in hits]
                prompt = self.builder(question, hits, 4096)
                start = perf_counter()
                result = once.answer(question, prompt)
                generation = perf_counter() - start
                writer.writerow([result.id, result.input_prompt, result.answer])
                file.flush()
                empty += int(not result.answer)
                record = dict(
                    asdict(result),
                    search_s=search_time,
                    generation_s=generation,
                    evidence=retrieved_ids,
                    retrieved_texts=retrieved_texts,
                    passages=prompt.n_passages,
                )
                print(json.dumps(record), file=trace, flush=True)
                print(
                    i + 1,
                    len(questions),
                    result.tokens,
                    round(search_time, 2),
                    round(generation, 2),
                    flush=True,
                )
        report = metrics(source, partial, labels)
        report["empty_answers"] = empty
        partial.rename(out)
        return report


def run(
    source: Path | None,
    folder: Path,
    builder: Builder = build_prompt,
    engine: type[Gemma] = Gemma,
    scoped: bool = False,
    profile: Path | None = None,
    pool: Path | None = None,
    factory: Callable[
        [HybridSearch, Path, Profile], Callable[[str], list[SearchResult]]
    ] = RankedSearch,
) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    set_all_seeds(1234)
    labels = None
    if source is None:
        source, labels = validation(folder)
    hardware = Hardware.select(torch.cuda.device_count())
    with Monitor(folder):
        retriever: Callable[[str], list[SearchResult]]
        config = Profile.load(profile) if profile else None
        if pool and config:
            retriever = Pool.load(pool, source).replay(config)
        else:
            search = build_search(DATA, hardware, reserve_generator=True)
            db = DATA / "db" / "chroma.sqlite3"
            if config:
                retriever = factory(search, db, config)
            else:
                retriever = ScopedSearch(search, db) if scoped else search
        generator = engine.load(DATA / "gemma", hardware.generation)
        experiment = Experiment(retriever, generator, builder)
        report = experiment.evaluate(source, folder, labels)
    rows = [json.loads(row) for row in (folder / "trace.jsonl").read_text().splitlines()]
    tokens = [int(row["tokens"]) for row in rows]
    times = [float(row["generation_s"]) for row in rows]
    report.update(
        seconds=perf_counter() - start,
        seed=1234,
        engine=engine.__name__,
        retriever="PoolReplay" if pool else type(retriever).__name__,
        profile=json.dumps(asdict(config), sort_keys=True) if config else None,
        max_tokens=max(tokens),
        generation_s=sum(times),
        retrieval_s=sum(row["search_s"] for row in rows),
        dataset="validation" if labels else "unlabelled",
        builder=builder.__name__,
    )
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    plot(folder, tokens, times)
    print(json.dumps(report), flush=True)


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", action="store_true")
    compression = parser.add_mutually_exclusive_group()
    parser.set_defaults(builder=build_prompt)
    compression.add_argument(
        "--compact", action="store_const", const=compact_prompt, dest="builder"
    )
    compression.add_argument("--packed", action="store_const", const=packed_prompt, dest="builder")
    compression.add_argument(
        "--focused", action="store_const", const=focused_prompt, dest="builder"
    )
    compression.add_argument(
        "--grounded", action="store_const", const=grounded_prompt, dest="builder"
    )
    compression.add_argument(
        "--precise", action="store_const", const=precise_prompt, dest="builder"
    )
    compression.add_argument("--lean", action="store_const", const=lean_prompt, dest="builder")
    compression.add_argument(
        "--trimmed", action="store_const", const=trimmed_prompt, dest="builder"
    )
    compression.add_argument("--direct", action="store_const", const=direct_prompt, dest="builder")
    compression.add_argument(
        "--tabular", action="store_const", const=tabular_prompt, dest="builder"
    )
    compression.add_argument(
        "--context-budget",
        type=int,
        metavar="TOKENS",
        help="Adaptively select at most TOKENS of evidence",
    )
    compression.add_argument(
        "--guarded-budget",
        type=int,
        metavar="TOKENS",
        help="Preserve short evidence and compress longer passages",
    )
    compression.add_argument(
        "--structured-budget",
        type=int,
        metavar="TOKENS",
        help="Guard short contexts and align named table rows and references",
    )
    compression.add_argument("--policy", type=Path)
    retrieval = parser.add_mutually_exclusive_group()
    retrieval.add_argument("--scoped", action="store_true")
    retrieval.add_argument("--profile", type=Path)
    parser.add_argument("--pool", type=Path)
    args = parser.parse_args(argv)
    if args.structured_budget is not None:
        if not 1 <= args.structured_budget <= 4096:
            parser.error("Evidence budget must be between 1 and 4096")
        args.builder = structured(args.structured_budget)
    if args.guarded_budget is not None:
        if not 1 <= args.guarded_budget <= 4096:
            parser.error("Evidence budget must be between 1 and 4096")
        args.builder = guarded(args.guarded_budget)
    if args.context_budget is not None:
        if not 1 <= args.context_budget <= 4096:
            parser.error("Evidence budget must be between 1 and 4096")
        args.builder = budget_builder(args.context_budget)
    if args.policy:
        args.builder = policy(json.loads(args.policy.read_text()))
    if args.pool and (not args.profile or not args.questions):
        parser.error("--pool requires --questions and --profile")
    return args


if __name__ == "__main__":
    args = arguments()
    run(
        args.questions,
        args.output,
        builder=args.builder,
        engine=LabelGemma if args.labels else Gemma,
        scoped=args.scoped,
        profile=args.profile,
        pool=args.pool,
    )
