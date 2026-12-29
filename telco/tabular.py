import re
from collections.abc import Iterator
from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.focus import direct_prompt

TABLE = re.compile(r"\btable\s+((?:\d+|[A-Z])(?:\.\d+)*(?:-\d+)?)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Fields:
    labels: tuple[str, ...]
    values: tuple[str, ...]
    raw: str

    def render(self) -> str:
        return (
            self.raw
            + "\n"
            + "\n".join(f"{k}: {v}" for k, v in zip(self.labels, self.values, strict=True))
        )


def rows(body: str, table: str) -> Iterator[Fields]:
    labels: tuple[str, ...] = ()
    active = True
    for line in body.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            if line:
                labels = ()
                title = TABLE.match(line.lstrip("#* "))
                if title:
                    active = title[1].lower() == table.lower()
            continue
        if not active or not line.endswith("|") or not re.search(r"\w", line):
            continue
        cells = tuple(c.strip() for c in line[1:-1].split("|"))
        if not labels:
            labels = cells
        elif len(labels) == len(cells) and all(labels) and len(set(labels)) == len(labels):
            yield Fields(labels, cells, line)


def aligned(q: ChallengeQuestion, hits: list[SearchResult]) -> str | None:
    tables = TABLE.findall(q.question)
    if len(tables) != 1:
        return None
    matches: set[Fields] = set()
    for hit in hits:
        for record in rows(hit.text, tables[0]):
            if not any(k.lower() in q.question.lower() for k in record.labels if len(k) > 2):
                continue
            if any(
                re.fullmatch(r"[a-zA-Z][\w-]{3,}", v)
                and re.search(r"(?<![\w-])" + re.escape(v) + r"(?![\w-])", q.question)
                for v in record.values
            ):
                matches.add(record)
    if len(matches) != 1:
        return None
    return next(iter(matches)).render()


def tabular_prompt(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    text = aligned(q, hits)
    if text is None:
        return direct_prompt(q, hits, cap)
    task = "Check the named column. Reply TRUE or FALSE."
    if q.options:
        options = "\n".join(f"{letter}. {value}" for letter, value in q.options.items())
        task = (
            f"Options:\n{options}\n\nRead the named column and match its exact value. Answer with"
            " only the letter of the correct option."
        )
    prompt = (
        f"Use only this table row and its column values.\n\n{text}\n\nQuestion:"
        f" {q.question}\n\n{task}"
    )
    tokens = count_tokens(prompt)
    if tokens > min(cap, 4096):
        return direct_prompt(q, hits, cap)
    return Prompt([{"role": "user", "content": prompt}], prompt, tokens, 1)
