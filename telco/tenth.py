import argparse
import re
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.balanced import prompt as baseline
from telco.candidates import Reference
from telco.generation import LabelGemma
from telco.lab import replay
from telco.relations import EXCEPT, roles, table
from telco.runner import Builder, run
from telco.tabular import TABLE
from telco.ten import Targeted
from telco.window import denied, make, route


def shrink(stem: str, body: str) -> bool:
    return not (
        re.search(
            r"____|\[value\]|\b(?:express|convert|data type|subclause|shall)\b", stem, re.IGNORECASE
        )
        or " = " in body
    )


def select(budget: int) -> Builder:
    reduced = make(budget, "plain")

    def build(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        hits = route(q.question, hits)
        if not hits:
            raise ValueError("Missing evidence")
        stem = Reference.parse(q.question).stem
        previous = baseline(q, hits, 4096)
        body = previous.input_prompt.partition("Passages:\n")[2].rpartition(
            "\n\nQuestion: " + q.question
        )[0]
        outer = re.sub(r'"[^"]*"', '""', stem)
        forced = not q.options and (denied(stem) or bool(EXCEPT.search(outer)))
        anchored = table(stem, hits) if TABLE.search(stem) else roles(stem, hits)
        if anchored and anchored != body and not re.search(r"____|\[value\]", stem):
            return reduced(q, hits, cap)
        if not forced and (TABLE.search(stem) or not shrink(stem, body)):
            if previous.n_tokens > min(cap, 4096):
                raise ValueError("Prompt exceeds capacity")
            return previous
        return reduced(q, hits, cap)

    build.__name__ = f"adaptive_{budget}"
    return build


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--move", action="store_true")
    args = parser.parse_args()
    builder = select(args.budget)
    if args.reference:
        replay(args.source, args.reference, args.out, builder, args.steps, args.move, False)
    else:
        if args.steps or args.move:
            raise ValueError("Development only")
        run(
            args.source,
            args.out,
            builder,
            LabelGemma,
            profile=Path("benchmarks/tuning/profile.json"),
            factory=Targeted,
        )
