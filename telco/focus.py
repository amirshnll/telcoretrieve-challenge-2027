import re
from collections.abc import Iterator
from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.compression import SPEC, terms


def passages(text: str) -> Iterator[str]:
    header = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not re.search(r"\w", line):
            continue
        if line.startswith("|"):
            if not header:
                header = line
                yield line
            else:
                yield f"{header}\n{line}"
        else:
            header = ""
            yield from re.split(r"(?<=\.)\s+(?=[A-Z])", line)


@dataclass(frozen=True)
class Focus:
    query: set[str]
    preserve_structure: bool = False

    def select(self, hits: list[SearchResult]) -> list[str]:
        candidates: dict[str, float] = {}
        chunks: list[str] = []
        for rank, hit in enumerate(hits):
            chunk = "\n".join(
                line.strip() for line in hit.text.splitlines() if re.search(r"\w", line)
            )
            if not chunk or chunk in chunks:
                continue
            chunks.append(chunk)
            if self.preserve_structure:
                continue
            for span in passages(chunk):
                words = terms(span)
                shared = len(words & self.query)
                if shared < 3:
                    continue
                coverage = shared / max(len(self.query), 1)
                score = coverage + 0.07 / (rank + 1)
                if coverage >= 0.58 and count_tokens(span) <= 190:
                    candidates[span] = max(score, candidates.get(span, 0.0))
        if not candidates:
            return chunks[:2]
        ranked = sorted(candidates, key=lambda s: -candidates[s])
        first = ranked[0]
        if candidates[first] >= 0.86 and not first.startswith("|"):
            return [first]
        for other in ranked[1:]:
            if (
                first not in other
                and other not in first
                and candidates[other] >= candidates[first] - 0.14
            ):
                return [first, other]
        return [first]


def select_context(q: ChallengeQuestion, hits: list[SearchResult]) -> list[str]:
    query = terms(SPEC.sub("", q.question))
    structured = bool(re.search(r"\b(?:table|clause|figure|annex)\b", q.question, re.IGNORECASE))
    return Focus(query, structured).select(hits)


def focused_prompt(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    spans = select_context(q, hits)
    choices = "".join(f"\n{letter}. {value}" for letter, value in q.options.items())
    instruction = "Reply with the correct letter." if choices else "Reply TRUE or FALSE."
    suffix = f"\n\n{q.question}{choices}\n{instruction}"
    while spans:
        prompt = "\n".join(spans) + suffix
        tokens = count_tokens(prompt)
        if tokens <= min(cap, 4096):
            return Prompt([{"role": "user", "content": prompt}], prompt, tokens, len(spans))
        spans.pop()
    raise ValueError(f"No evidence within the token limit for {q.id}")


def grounded_prompt(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    return verified(q, hits, cap, "You answer 3GPP questions using only the supplied evidence.\n\n")


def direct_prompt(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    return verified(
        q, hits, cap, "You answer 3GPP questions using only the supplied evidence.\n\n", direct=True
    )


def trimmed_prompt(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    return verified(q, hits, cap, "")


def verified(
    q: ChallengeQuestion, hits: list[SearchResult], cap: int, preamble: str, *, direct: bool = False
) -> Prompt:
    return format_evidence(q, select_context(q, hits), cap, preamble, direct)


def direct_evidence(q: ChallengeQuestion, spans: list[str], cap: int) -> Prompt:
    return format_evidence(
        q, spans, cap, "You answer 3GPP questions using only the supplied evidence.\n\n", True
    )


def format_evidence(
    q: ChallengeQuestion, spans: list[str], cap: int, preamble: str, direct: bool
) -> Prompt:
    spans = list(spans)
    if q.options:
        options = "\n".join(f"{letter}. {text}" for letter, text in q.options.items())
        if direct:
            task = (
                f"Options:\n{options}\n\nMatch exact values and units. Answer with the letter only."
            )
        else:
            task = (
                f"Options:\n{options}\n\nMatch the exact value and units in the passage. Answer"
                " with only the letter of the correct option."
            )
    elif direct:
        task = (
            "Verify the entire statement. If any entity, action, condition or value differs, answer"
            " FALSE. Otherwise answer TRUE."
        )
    else:
        task = (
            "Verify the entire statement. If the entity, action, condition or value differs from"
            " the passage, answer FALSE. Otherwise answer TRUE."
        )
    while spans:
        evidence = "\n".join(spans)
        text = f"{preamble}Passages:\n{evidence}\n\nQuestion: {q.question}\n\n{task}"
        tokens = count_tokens(text)
        if tokens <= min(cap, 4096):
            return Prompt([{"role": "user", "content": text}], text, tokens, len(spans))
        spans.pop()
    raise ValueError(f"No evidence within the token limit for {q.id}")
