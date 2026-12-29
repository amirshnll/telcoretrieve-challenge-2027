import re
from collections.abc import Iterator
from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.compression import terms
from telco.focus import select_context
from telco.ranking import Signals, measurements


@dataclass(frozen=True)
class Record:
    caption: str
    header: str
    row: str

    def render(self) -> str:
        return "\n".join(part for part in (self.caption, self.header, self.row) if part)


def table_rows(body: str) -> Iterator[Record]:
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    header = ""
    caption = ""
    for i, line in enumerate(lines):
        if not line.startswith("|"):
            header = ""
            caption = line if re.match(r"^(?:[*# ]*)Table\s+\w", line, re.IGNORECASE) else ""
            continue
        if not re.search(r"\w", line):
            continue
        if i + 1 < len(lines) and re.fullmatch(r"\|[- :|]+\|", lines[i + 1]):
            header = line
            continue
        yield Record(caption, header, line)


def extracts(q: ChallengeQuestion, hits: list[SearchResult]) -> list[str]:
    signals = Signals.parse(q.question)
    rows: dict[str, float] = {}
    for rank, hit in enumerate(hits):
        for row in table_rows(hit.text):
            words = terms(row.row)
            field = bool(words & signals.fields)
            numeric = bool(measurements(row.row) & signals.numbers)
            overlap = len(words & signals.words)
            if not (field or numeric or (signals.table and overlap >= 3)):
                continue
            body = row.render()
            if count_tokens(body) > 240:
                continue
            value = signals.score(body) + 0.12 / (1 + rank)
            rows[body] = max(rows.get(body, 0.0), value)
    ordered = sorted(rows, key=lambda k: -rows[k])
    if ordered and rows[ordered[0]] >= 0.58:
        return [s for s in ordered[:2] if rows[s] >= rows[ordered[0]] - 0.09]
    return select_context(q, hits)


def assemble(q: ChallengeQuestion, hits: list[SearchResult], cap: int, brief: bool) -> Prompt:
    spans = extracts(q, hits)
    if q.options:
        options = "\n".join(f"{letter}. {text}" for letter, text in q.options.items())
        instruction = (
            "Choose the matching option. Letter only."
            if brief
            else (
                "Match the requested entity, condition and exact value, including units. Answer"
                " with only the letter of the correct option."
            )
        )
        task = f"Options:\n{options}\n\n{instruction}"
    else:
        task = (
            "Check the entity, condition and value. Reply TRUE only if the entire statement is"
            " supported, otherwise FALSE."
            if brief
            else (
                "Compare each claim with the passage. If the entity, action, negation, condition,"
                " number or unit differs, answer FALSE. Otherwise answer TRUE."
            )
        )
    while spans:
        evidence = "\n".join(spans)
        prefix = "Evidence:" if brief else "Use only the supplied 3GPP evidence.\n\nPassages:"
        text = f"{prefix}\n{evidence}\n\nQuestion: {q.question}\n\n{task}"
        tokens = count_tokens(text)
        if tokens <= min(4096, cap):
            return Prompt([{"role": "user", "content": text}], text, tokens, len(spans))
        spans.pop()
    raise ValueError(f"No evidence within the prompt limit for {q.id}")


def precise_prompt(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    return assemble(q, hits, cap, False)


def lean_prompt(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    return assemble(q, hits, cap, True)
