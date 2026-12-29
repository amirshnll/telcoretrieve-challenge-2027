import re
from collections.abc import Callable

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.budget import guarded
from telco.focus import direct_evidence
from telco.ranking import Signals
from telco.spans import parse
from telco.tabular import TABLE, aligned

CLAUSE = re.compile(r"\b(?:subclause|clause|section)\s+((?:\d+|[A-Z])(?:\.\d+)+)\b", re.IGNORECASE)


def references(question: str, hits: list[SearchResult], limit: int) -> list[str]:
    clauses = CLAUSE.findall(question)
    if len(clauses) != 1 or not re.search(r"\btables?\b", question, re.IGNORECASE):
        return []
    signals = Signals.parse(question)
    clause = clauses[0].lower()
    candidates: dict[str, float] = {}
    for hit in hits:
        for span in parse(hit.text):
            if span.table or re.search(r"\.{3,}\s*\d+\s*$", span.body):
                continue
            if not any(t.lower().startswith(clause + "-") for t in TABLE.findall(span.body)):
                continue
            text = "\n".join(part for part in (span.caption, span.body) if part)
            if count_tokens(text) > limit:
                text = span.body
            if count_tokens(text) <= limit:
                candidates[text] = signals.score(span.body) + 0.25 * signals.score(text)
    ordered = sorted(candidates, key=lambda k: -candidates[k])
    return ordered[:1]


def structured(limit: int) -> Callable[[ChallengeQuestion, list[SearchResult], int], Prompt]:
    fallback = guarded(limit)

    def build(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        row = aligned(q, hits)
        if row and count_tokens(row) <= limit:
            return direct_evidence(q, [row], cap)
        spans = references(q.question, hits, limit)
        if spans:
            return direct_evidence(q, spans, cap)
        return fallback(q, hits, cap)

    build.__name__ = f"structured_{limit}"
    return build
