import argparse
import re
from difflib import SequenceMatcher
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.candidates import Reference
from telco.conditional import conditional, reference_only
from telco.generation import LabelGemma
from telco.meaning import equivalents
from telco.ninth import Assisted
from telco.ninth import prompt as concise
from telco.runner import run
from telco.selective import boundary
from telco.selective import prompt as careful
from telco.tabular import TABLE


def literal(stem: str, evidence: str) -> bool:
    words = re.findall(r"\w+", stem.casefold())
    ref = re.findall(r"\w+", evidence.casefold())
    span = SequenceMatcher(None, words, ref, autojunk=False).find_longest_match().size
    return span >= max(7, 0.7 * len(words))


def unanchored(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    stem = Reference.parse(q.question).stem
    if (
        boundary(stem)
        or TABLE.search(stem)
        or re.search(r"_{2,}|\[value\]|\b(?:express|convert|data type)\b", stem, re.IGNORECASE)
    ):
        return careful(q, hits, cap)
    old = (
        conditional(q, hits[:5], 4096)
        .input_prompt.partition("Passages:\n")[2]
        .rpartition("\n\nQuestion: " + q.question)[0]
    )
    if equivalents(old, " ".join((stem, *q.options.values()))):
        return careful(q, hits, cap)
    if not q.options and (literal(stem, old) or re.search(r"\bshall\b", stem, re.IGNORECASE)):
        return careful(q, hits, cap)
    if q.options and literal(stem, old) and len(stem.split()) >= 12:
        return careful(q, hits, cap)
    return concise(q, hits, cap)


def prompt(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    stem = Reference.parse(q.question).stem
    if reference_only(stem) or re.search(
        r"\b(?:specified|defined|given|described|stated) in (?:clause|subclause|section)\b",
        stem,
        re.IGNORECASE,
    ):
        return conditional(q, hits[:5], cap)
    return unanchored(q, hits, cap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--unanchored", action="store_true")
    args = parser.parse_args()
    if args.unanchored and not args.replay:
        parser.error("Ablation requires a development replay")
    if args.replay:
        from telco.probe import experiment

        experiment(args.source, args.out, args.replay, unanchored if args.unanchored else prompt)
    else:
        run(
            args.source,
            args.out,
            prompt,
            LabelGemma,
            profile=Path("benchmarks/tuning/profile.json"),
            factory=Assisted,
        )
