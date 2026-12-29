import argparse
import re
from difflib import SequenceMatcher
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.candidates import Reference
from telco.conditional import conditional
from telco.eighth import render
from telco.generation import LabelGemma
from telco.meaning import equivalents
from telco.ninth import Assisted, passages
from telco.reason import contrast
from telco.runner import run
from telco.tabular import TABLE


def boundary(text: str) -> str:
    comparisons = {
        "<=": r"(?:no|not) (?:more|greater|higher|longer) than|at most",
        ">=": r"(?:no|not) (?:less|lower|shorter|fewer) than|at least",
        "<": r"(?:less|lower|shorter|fewer) than|below",
        ">": r"(?:more|higher|longer|greater) than|above",
    }
    pattern = "|".join(f"({v})" for v in comparisons.values())
    matches = list(re.finditer(r"\b(?:" + pattern + r")\b", text.lower()))
    if len(matches) != 1 or re.search(
        r"\b(?:not|never|no)\s*$", text[: matches[0].start()], re.IGNORECASE
    ):
        return ""
    return next(k for k, g in zip(comparisons, matches[0].groups(), strict=True) if g)


def explicit(stem: str, body: str) -> bool:
    if re.search(r"_{2,}|\[value\]|\b(?:express|convert|data type|shall)\b", stem, re.IGNORECASE):
        return True
    words = re.findall(r"\w+", stem.casefold())
    ref = re.findall(r"\w+", body.casefold())
    return SequenceMatcher(None, words, ref, autojunk=False).find_longest_match().size >= 7


def prompt(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    stem = Reference.parse(q.question).stem
    body = passages(q, hits)
    previous = conditional(q, hits[:5], 4096)
    old = previous.input_prompt.partition("Passages:\n")[2].rpartition(
        "\n\nQuestion: " + q.question
    )[0]
    op = boundary(stem)
    if not op and (
        TABLE.search(stem)
        or explicit(stem, old)
        or equivalents(old, " ".join((stem, *q.options.values())))
    ):
        if (
            body == old or not TABLE.search(stem) and "[value]" not in stem
        ) and previous.n_tokens <= min(cap, 4096):
            return previous
        return render(q, body, cap)
    choices = "".join(f"\n{k}. {v}" for k, v in q.options.items())
    task = "Letter only." if choices else "TRUE or FALSE?"
    if op:
        task = f"Compare using {op}. " + task
    elif contrast(stem):
        task = "Check negation. " + task
    text = f"Passages:\n{body}\n\nQuestion: {q.question}{choices}\n{task}"
    tokens = count_tokens(text)
    if tokens > min(cap, 4096):
        raise ValueError("Prompt exceeds capacity")
    return Prompt([{"role": "user", "content": text}], text, tokens, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.replay:
        from telco.probe import experiment

        experiment(args.source, args.out, args.replay, prompt)
    else:
        run(
            args.source,
            args.out,
            prompt,
            LabelGemma,
            profile=Path("benchmarks/tuning/profile.json"),
            factory=Assisted,
        )
