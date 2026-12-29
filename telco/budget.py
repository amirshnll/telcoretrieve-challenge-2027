from collections.abc import Callable
from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.compression import terms
from telco.focus import direct_evidence, select_context
from telco.ranking import Signals, measurements
from telco.spans import SENTENCE, Span, cells, normalized, parse
from telco.tabular import TABLE


@dataclass(frozen=True)
class RankedSpan:
    span: Span
    score: float
    shared: set[str]
    amounts: set[str]
    coverage: float
    exact: bool


def rank(q: ChallengeQuestion, hits: list[SearchResult]) -> list[RankedSpan]:
    signals = Signals.parse(q.question)
    tables = {t.lower() for t in TABLE.findall(q.question)}
    query = signals.words
    unique: dict[tuple[str, str, str], RankedSpan] = {}
    for i, hit in enumerate(hits):
        for span in parse(hit.text):
            title = {t.lower() for t in TABLE.findall(span.caption)}
            if span.table and tables and title and not tables & title:
                continue
            body = span.body
            text = f"{span.caption}\n{span.header}\n{body}"
            shared = terms(text) & query
            coverage = len(shared) / max(1, len(query))
            amounts = measurements(body)
            exact = False
            if span.table and body.endswith("|"):
                values = cells(body)
                exact = any(
                    len(v) > 3
                    and v.lower() in query
                    and v.lower()
                    not in {
                        "true",
                        "false",
                        "string",
                        "integer",
                        "boolean",
                        "number",
                        "mandatory",
                        "optional",
                    }
                    for v in values[:2]
                )
            score = signals.score(body) + 0.25 * coverage + 0.065 / (1 + i)
            if span.header or span.caption:
                score += 0.18 * signals.score(text)
            if exact:
                score += 0.85
            if amounts & signals.numbers:
                score += 0.32
            elif amounts and signals.numbers and span.table:
                score -= 0.18
            key = (normalized(body), span.header, span.caption)
            entry = RankedSpan(span, score, shared, amounts, coverage, exact)
            if key not in unique or entry.score > unique[key].score:
                unique[key] = entry
    return sorted(unique.values(), key=lambda r: -r.score)


def excerpt(body: str, query: set[str], limit: int) -> str:
    words = body.split()
    if not words:
        return ""
    weights = [len(terms(w) & query) for w in words]
    width = min(max(1, limit // 3), len(words))
    score = sum(weights[:width])
    best, offset = score, 0
    for i in range(width, len(words)):
        score += weights[i] - weights[i - width]
        if score > best:
            best, offset = score, i - width + 1
    left = max(0, offset - width // 3)
    right = min(len(words), offset + width)

    def render() -> str:
        return (
            ("... " if left else "")
            + " ".join(words[left:right])
            + (" ..." if right < len(words) else "")
        )

    while left < right and count_tokens(render()) > limit:
        if left < offset or weights[left] < weights[right - 1]:
            left += 1
        else:
            right -= 1
    if left >= right:
        return ""
    result = render()
    while right < len(words):
        right += 1
        if count_tokens(render()) > limit:
            right -= 1
            break
        result = render()
    return result


def project(span: Span, query: set[str], limit: int) -> str:
    if not span.header:
        return ""
    pairs = list(zip(cells(span.header), cells(span.body), strict=True))

    def priority(index: int) -> tuple[int, int]:
        key, value = pairs[index]
        return (
            -int(index == 0) - int(bool(query & terms(key))) - int(bool(query & terms(value))),
            index,
        )

    selected: list[str] = []
    for idx in sorted(range(len(pairs)), key=priority):
        name, value = pairs[idx]
        candidate = f"{name}: {value}"
        if value and name and count_tokens("\n".join([*selected, candidate])) <= limit:
            selected.append(candidate)
    return "\n".join(selected) if len(selected) >= 2 else ""


def display(entry: RankedSpan, seen: set[str], query: set[str]) -> str:
    span = entry.span
    prefix = []
    if span.caption and (span.table or ":" in span.caption or terms(span.caption) & query):
        prefix.extend(span.caption.splitlines())
    if span.header:
        prefix.append(span.header)
    return "\n".join([s for s in prefix if s not in seen] + [span.body])


def redundant(candidate: RankedSpan, selected: list[RankedSpan]) -> bool:
    for old in selected:
        left = normalized(old.span.body)
        right = normalized(candidate.span.body)
        if left == right and (
            not candidate.span.caption
            or not old.span.caption
            or old.span.caption == candidate.span.caption
        ):
            return True
        if (
            len(right) > 25
            and right in left
            and old.amounts == candidate.amounts
            and not candidate.span.table
        ):
            return True
    return False


@dataclass(frozen=True)
class ContextBudget:
    limit: int

    def __post_init__(self) -> None:
        if not 1 <= self.limit <= 4096:
            raise ValueError("Invalid evidence limit")

    def choose(self, q: ChallengeQuestion, hits: list[SearchResult]) -> list[str]:
        entries = rank(q, hits)
        if not entries:
            raise ValueError("No passages")
        signals = Signals.parse(q.question)
        first = entries[0]
        chunks: list[str] = []
        selected: list[RankedSpan] = []
        covered: set[str] = set()
        seen: set[str] = set()
        for item in entries:
            if selected:
                if redundant(item, selected):
                    continue
                new = item.shared - covered
                missing = item.amounts & signals.numbers - set().union(
                    *(s.amounts for s in selected)
                )
                if not item.shared or item.score < max(0.13, first.score * 0.43):
                    continue
                if first.exact and not item.exact and not missing:
                    continue
                if not new and not missing:
                    if first.coverage >= 0.84 and not first.span.table and not item.amounts:
                        continue
                    if item.score < first.score * 0.84:
                        continue
                if (
                    first.exact
                    and not new
                    and not missing
                    and not item.amounts
                    and item.score < first.score * 0.95
                ):
                    continue
            piece = display(item, seen, signals.words)
            if count_tokens("\n".join([*chunks, piece])) > self.limit:
                if selected:
                    continue
                if count_tokens(item.span.body) <= self.limit:
                    piece = item.span.body
                else:
                    piece = project(item.span, signals.words, self.limit) or excerpt(
                        item.span.body, signals.words, self.limit
                    )
                    if not piece:
                        continue
            chunks.append(piece)
            selected.append(item)
            covered.update(item.shared)
            seen.update(piece.splitlines())
            if len(chunks) >= 4 or (not first.shared and not first.exact):
                break
        if not chunks:
            raise ValueError(f"No usable evidence for {q.id}")
        return chunks


def compression(limit: int) -> Callable[[ChallengeQuestion, list[SearchResult], int], Prompt]:
    budget = ContextBudget(limit)

    def build(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        chunks = budget.choose(q, hits)
        return direct_evidence(q, chunks, cap)

    build.__name__ = f"context_{limit}"
    return build


def separate_leads(text: str) -> str:
    return "\n".join(
        "\n".join(SENTENCE.split(line))
        if line.endswith(":") and not line.startswith(("#", "|"))
        else line
        for line in text.splitlines()
    )


def guarded(limit: int) -> Callable[[ChallengeQuestion, list[SearchResult], int], Prompt]:
    budget = ContextBudget(limit)

    def build(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        prior = select_context(q, hits)
        base = "\n".join(prior)
        lines = [normalized(s) for s in base.splitlines() if s.strip()]
        relevant = terms(q.question)
        if (
            prior
            and count_tokens(base) <= limit
            and not TABLE.search(q.question)
            and len(lines) == len(set(lines))
            and all(len(relevant & terms(s)) >= 3 for s in prior)
        ):
            return direct_evidence(q, prior, cap)
        prepared = [
            SearchResult(separate_leads(h.text), h.distance, h.metadata, h.doc_id) for h in hits
        ]
        return direct_evidence(q, budget.choose(q, prepared), cap)

    build.__name__ = f"guarded_{limit}"
    return build
