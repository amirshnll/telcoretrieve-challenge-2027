import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.balanced import prompt as previous
from telco.candidates import Reference
from telco.conditional import Router
from telco.generation import LabelGemma
from telco.lab import replay
from telco.meaning import features, measures
from telco.ninth import Assisted
from telco.ranking import Profile
from telco.reason import content
from telco.relations import EXCEPT, NEG, gloss, logic, roles, secondary, table
from telco.retrieval import HybridSearch
from telco.runner import Builder, run
from telco.spans import SENTENCE
from telco.tabular import TABLE


@dataclass(frozen=True)
class Targeted:
    base: HybridSearch
    path: Path
    profile: Profile

    def __call__(self, q: str) -> list[SearchResult]:
        if secondary(Reference.parse(q).stem):
            return Assisted(self.base, self.path, self.profile)(q)
        return Router(self.base, self.path, self.profile)(q)


def compress(q: ChallengeQuestion, body: str, budget: int) -> str:
    if (
        count_tokens(body) <= budget
        or "|" in body
        or EXCEPT.search(body)
        or re.search(
            r"\b(?:however|but|instead|if so|in this case|in that case|provided|otherwise)\b",
            body,
            re.IGNORECASE,
        )
    ):
        return body
    stem = Reference.parse(q.question).stem
    target = content(stem)
    options = {v.lower() for v in q.options.values()}
    pieces = [s.strip() for line in body.splitlines() for s in SENTENCE.split(line) if s.strip()]
    if len(pieces) < 2 or not target:
        return body

    def score(line: str) -> float:
        return (
            len(features(line) & target)
            + 0.6 * sum(x in line.lower() for x in options)
            + 0.5 * bool(measures(line))
        )

    best = max(range(len(pieces)), key=lambda i: score(pieces[i]))
    if score(pieces[best]) < 1:
        return body
    chosen = {best}
    for i, line in enumerate(pieces):
        if i == best:
            continue
        if (
            NEG.search(line)
            or measures(line)
            or re.match(r"^(?:#|\*\*|[A-Za-z]+ = )", line)
            or score(line) >= score(pieces[best]) * 0.7
        ):
            chosen.add(i)
    for i in sorted(set(range(len(pieces))) - chosen, key=lambda j: -score(pieces[j])):
        if count_tokens("\n".join(pieces[j] for j in sorted(chosen | {i}))) <= budget:
            chosen.add(i)
    return "\n".join(pieces[i] for i in sorted(chosen))


def policy(budget: int, style: str = "scope") -> Builder:
    if not 20 <= budget <= 150 or style not in {"scope", "plain", "front"}:
        raise ValueError("Invalid policy")

    def build(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        if not hits:
            raise ValueError("Empty evidence")
        stem = Reference.parse(q.question).stem
        prior = previous(q, hits, 4096)
        old = prior.input_prompt.partition("Passages:\n")[2].rpartition(
            "\n\nQuestion: " + q.question
        )[0]
        if TABLE.search(stem):
            anchor = table(stem, hits)
        else:
            anchor = roles(stem, hits) or gloss(stem, hits)
        outer = re.sub(r'"[^"]*"', "", stem)
        hint = "" if q.options else logic(outer)
        if (
            not hint
            and (not anchor or anchor == old)
            and (
                "____" in stem
                or "[value]" in stem
                or "shall " in stem
                or re.search(r"\b(?:express|convert|data type|subclause)\b", stem, re.IGNORECASE)
                or " = " in old
            )
        ):
            if prior.n_tokens > min(cap, 4096):
                raise ValueError("Prompt exceeds capacity")
            return prior
        body = anchor or compress(q, old, budget)
        if not body or count_tokens(body) > 150:
            raise ValueError("Invalid context")
        options = "".join(f"\n{k}. {v}" for k, v in q.options.items())
        task = "Letter only." if options else "TRUE or FALSE?"
        if style != "plain" and hint:
            task = hint + " " + task
        text = f"Passages:\n{body}\n\nQuestion: {q.question}{options}"
        text = task + "\n" + text if style == "front" else text + "\n" + task
        n = count_tokens(text)
        if n > min(cap, 4096):
            raise ValueError("Prompt exceeds capacity")
        return Prompt([{"role": "user", "content": text}], text, n, 1)

    build.__name__ = f"ten_{style}_{budget}"
    return build


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--style", default="scope")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--move", action="store_true")
    args = parser.parse_args()
    builder = policy(args.budget, args.style)
    if args.reference:
        replay(args.source, args.reference, args.out, builder, args.steps, args.move, True)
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
