import argparse
import re
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.balanced import prompt
from telco.candidates import Reference
from telco.evidence11 import Lean, SplitSearch, joint, linked, narrow
from telco.generation import LabelGemma
from telco.lab import replay
from telco.ninth import Assisted
from telco.polarity import FORCE, MODAL, QUOTED, bind, build, emit, scope
from telco.runner import Builder, run
from telco.tabular import TABLE


def keep(stem: str, hits: list[SearchResult]) -> list[SearchResult]:
    return hits[:5] if narrow(stem) else hits


def modal(stem: str, options: dict[str, str]) -> bool:
    if "____" not in stem:
        return False
    if options:
        return all(MODAL.fullmatch(x) for x in options.values())
    return bool(
        re.search(r"\b(?:modal|omitted verb)\b", stem, re.IGNORECASE)
        or any(MODAL.fullmatch(x) for x in QUOTED.findall(stem))
    )


def clarify(stem: str) -> str:
    if not QUOTED.search(stem):
        return ""
    count = scope(stem)
    if count == 2:
        return "Two negatives cancel. Does the proposed value match? TRUE or FALSE?"
    if count == 1 and re.search(
        r'\b(?:incorrect to (?:give|supply|call)|is not "|does not (?:denote|mean|equal))',
        stem,
        re.IGNORECASE,
    ):
        return "Does the proposed answer differ from the evidence? TRUE or FALSE?"
    return ""


def render(q: ChallengeQuestion, body: str, task: str, cap: int) -> Prompt:
    return emit(q, body, task, cap)


def matrix(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    stem = Reference.parse(q.question).stem
    body = bind(stem, [h.text for h in hits])
    found = MODAL.findall(body)
    op = scope(stem)
    if len(found) != 1 or op is None:
        return build("focus")(q, hits, cap)
    word = found[0].lower()
    values = [x for x in QUOTED.findall(stem) if MODAL.fullmatch(x)]
    force = FORCE.search(QUOTED.sub("", stem))
    if q.options:
        task = f'Which option is "{word}"? Letter only.'
    elif force:
        labels = {
            "must": "requirement",
            "shall": "requirement",
            "may": "permission",
            "should": "recommendation",
        }
        task = f"Source: {labels[word]}. Claim: {force[0]}. Same meaning? TRUE or FALSE?"
    elif len(values) == 1:
        question = "Different words?" if op == 1 else "Same word?"
        task = f"Source: {word}. Proposed: {values[0]}. {question} TRUE or FALSE?"
    else:
        return build("focus")(q, hits, cap)
    return render(q, body, task, cap)


def policy(mode: str) -> Builder:
    if mode not in {"link", "cost", "focus", "matrix", "neg", "full"}:
        raise ValueError(mode)

    def form(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        stem = Reference.parse(q.question).stem
        if mode == "cost":
            return prompt(q, keep(stem, hits), cap)
        anchor = linked(stem, hits) if TABLE.search(stem) else ""
        if anchor:
            return render(q, anchor, "Letter only." if q.options else "TRUE or FALSE?", cap)
        if mode == "link":
            return prompt(q, hits, cap)
        text = joint(stem, hits)
        if text:
            return render(
                q,
                text,
                "Letter only."
                if q.options
                else "Check both claims. TRUE only if both match. TRUE or FALSE?",
                cap,
            )
        if modal(stem, q.options):
            return (matrix if mode in {"matrix", "full"} else build("focus"))(q, hits, cap)
        base = prompt(q, hits, cap)
        if mode in {"neg", "full"} and not q.options and (task := clarify(stem)):
            body = base.input_prompt.partition("Passages:\n")[2].rpartition(
                "\n\nQuestion: " + q.question
            )[0]
            return render(q, body, task, cap)
        return base

    return form


def matched(mode: str) -> Builder:
    builder = policy(mode)

    def form(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        selected = hits if mode == "link" else keep(Reference.parse(q.question).stem, hits)
        return builder(q, selected, cap)

    return form


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.reference:
        replay(args.source, args.reference, args.out, matched(args.mode))
    else:
        factory = Assisted if args.mode == "link" else Lean if args.mode == "cost" else SplitSearch
        run(
            args.source,
            args.out,
            policy(args.mode),
            LabelGemma,
            profile=Path("benchmarks/tuning/profile.json"),
            factory=factory,
        )
