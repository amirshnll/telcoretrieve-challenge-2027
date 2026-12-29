import argparse
import re
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.balanced import prompt as baseline
from telco.candidates import Reference
from telco.generation import LabelGemma
from telco.lab import replay
from telco.meaning import features, measures
from telco.reason import FRAME, content
from telco.relations import EXCEPT, NEG, gloss, logic, roles, secondary, table
from telco.runner import Builder, run
from telco.selective import boundary
from telco.tabular import TABLE
from telco.ten import Targeted


def route(q: str, hits: list[SearchResult]) -> list[SearchResult]:
    return hits if secondary(Reference.parse(q).stem) else hits[:5]


def denied(q: str) -> bool:
    stem = re.sub(r'"[^"]*"', '""', q)
    return (
        not boundary(stem)
        and not EXCEPT.search(stem)
        and len(NEG.findall(stem)) == 1
        and bool(
            re.search(
                r"\b(?:it is incorrect to|(?:is|are|does|do) not"
                r' (?:"|define|denote|match|mean|equal|\d))',
                stem,
                re.IGNORECASE,
            )
        )
    )


def excerpt(q: ChallengeQuestion, body: str, budget: int) -> str:
    if (
        count_tokens(body) <= budget
        or "|" in body
        or NEG.search(body)
        or EXCEPT.search(body)
        or re.search(
            r"\b(?:however|otherwise|but|instead|if|except|unless)\b| = ", body, re.IGNORECASE
        )
    ):
        return body
    words = list(re.finditer(r"\S+", body))
    target = content(q.question)
    opts = [s.casefold() for s in q.options.values()]
    amounts = measures(body)
    best = 0.0
    result = body
    end = 0
    for start, m in enumerate(words):
        end = max(start, end)
        while end < len(words) and count_tokens(body[m.start():words[end].end()]) <= budget:
            end += 1
        if start == end:
            continue
        piece = body[m.start():words[end - 1].end()]
        if amounts and not amounts <= measures(piece):
            continue
        score = len(target & features(piece)) + 0.7 * sum(o in piece.casefold() for o in opts)
        score += 0.2 * int(start == 0) + 0.1 * int(end == len(words))
        if score > best:
            result = piece
            best = score
    return result if best >= 1 else body


def make(budget: int, style: str = "compare") -> Builder:
    if style not in {"compare", "plain", "front"} or not 20 <= budget <= 150:
        raise ValueError("Invalid policy")

    def build(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        hits = route(q.question, hits)
        if not hits:
            raise ValueError("Missing evidence")
        stem = Reference.parse(q.question).stem
        previous = baseline(q, hits, 4096)
        old = previous.input_prompt.partition("Passages:\n")[2].rpartition(
            "\n\nQuestion: " + q.question
        )[0]
        anchor = table(stem, hits) if TABLE.search(stem) else roles(stem, hits) or gloss(stem, hits)
        outer = re.sub(r'"[^"]*"', '""', stem)
        negative = denied(stem) and not q.options
        protected = bool(
            re.search(
                r"____|\[value\]|\b(?:express|convert|data type|subclause|shall)\b",
                stem,
                re.IGNORECASE,
            )
            or " = " in old
        )
        if (
            protected
            and not negative
            and not boundary(outer)
            and not (anchor and (FRAME.search(stem) or TABLE.search(stem)) and anchor != old)
        ):
            if previous.n_tokens > min(cap, 4096):
                raise ValueError("Exceeded cap")
            return previous
        body = anchor or excerpt(q, old, budget)
        if not body.strip() or count_tokens(body) > 150:
            raise ValueError("Invalid evidence")
        options = "".join(f"\n{k}. {v}" for k, v in q.options.items())
        task = "Letter only." if options else "TRUE or FALSE?"
        if not options:
            if negative and style != "plain":
                task = "Negated claim. Matching value means FALSE, differing value means TRUE."
            elif (
                EXCEPT.search(outer)
                or boundary(outer)
                or re.search(r"\b(?:must|shall|should|may) not\b", outer, re.IGNORECASE)
            ):
                task = logic(outer) + " " + task
        text = f"Passages:\n{body}\n\nQuestion: {q.question}{options}"
        text = task + "\n" + text if style == "front" else text + "\n" + task
        n = count_tokens(text)
        if n > min(cap, 4096):
            raise ValueError("Exceeded cap")
        return Prompt([{"role": "user", "content": text}], text, n, 1)

    build.__name__ = f"window_{budget}_{style}"
    return build


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--style", default="compare")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--move", action="store_true")
    args = parser.parse_args()
    builder = make(args.budget, args.style)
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
