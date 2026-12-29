import re
from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt, build_prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

SPEC = re.compile(r"\b(?:TS|TR)\s+(\d{2}\.\d{3})(-\d+)?\b", re.IGNORECASE)
NOISE = frozenset(
    [
        "the",
        "of",
        "to",
        "is",
        "in",
        "an",
        "and",
        "what",
        "which",
        "a",
        "according",
        "for",
        "are",
        "on",
        "from",
        "does",
        "by",
        "with",
        "that",
        "3gpp",
        "rel",
        "ts",
        "tr",
    ]
)


def terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", text.lower())) - NOISE


@dataclass(frozen=True)
class ContextSelector:
    question: str

    def rank(self, hits: list[SearchResult]) -> list[str]:
        query = terms(self.question)
        specs = SPEC.findall(self.question)
        scores: dict[str, float] = {}
        for index, hit in enumerate(hits):
            metadata = hit.metadata or {}
            matches = any(
                metadata.get("spec_number") == number
                and (
                    not part
                    or str(metadata.get("filename", "")).startswith(
                        number.replace(".", "") + part + "."
                    )
                )
                for number, part in specs
            )
            prior = (2.5 if matches else 0.0) + 2 / (index + 1)
            lines = [line.strip() for line in hit.text.splitlines() if re.search(r"\w", line)]
            for i, line in enumerate(lines):
                if len(line) < 4:
                    continue
                pieces = (
                    re.split(r"(?<=[.!?])\s+(?=[A-Z])", line)
                    if count_tokens(line) > 110
                    else [line]
                )
                for piece in pieces:
                    shared = query & terms(piece)
                    score = prior + sum(1.0 + min(1.0, len(t) / 10) for t in sorted(shared))
                    if piece.startswith("|") and i and lines[i - 1].startswith("|") and i == 1:
                        piece = lines[i - 1] + "\n" + piece
                    scores[piece] = max(scores.get(piece, 0.0), score)
        return sorted(scores, key=lambda value: -scores[value])


def compact_prompt(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    options = "".join(f"\n{k}. {v}" for k, v in q.options.items())
    instruction = "Reply with the letter only." if options else "Reply TRUE or FALSE."
    suffix = f"\n\n{q.question}{options}\n{instruction}"
    selected: list[str] = []
    budget = min(cap, 4096, count_tokens(suffix) + 175)
    ranked = ContextSelector(q.question).rank(hits)
    for line in ranked:
        if len(selected) >= 4:
            break
        if any(line in existing for existing in selected):
            continue
        proposed = "\n".join([*selected, line]) + suffix
        if count_tokens(proposed) <= budget:
            selected.append(line)
    if not selected and ranked and count_tokens(ranked[0] + suffix) <= min(cap, 4096):
        selected.append(ranked[0])
    if not selected:
        raise ValueError(f"No evidence within the prompt limit for {q.id}")
    text = "\n".join(selected) + suffix
    return Prompt([{"role": "user", "content": text}], text, count_tokens(text), len(selected))


def packed_prompt(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    selected: list[SearchResult] = []
    seen: set[str] = set()
    for hit in hits:
        lines = [
            line.strip() for line in hit.text.splitlines() if not re.fullmatch(r"[\s|:\-]+", line)
        ]
        text = "\n".join(lines).strip()
        if not text or text in seen:
            continue
        selected.append(SearchResult(text, hit.distance, hit.metadata, hit.doc_id))
        seen.add(text)
        if len(selected) == 2:
            break
    if not selected:
        raise ValueError(f"No usable evidence for {q.id}")
    return build_prompt(q, selected, min(4096, cap))
