import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from telco.language14 import normalized
from telco.spans import cells, parse


@dataclass(frozen=True)
class Association:
    column: str
    keys: tuple[str, str]
    values: tuple[str, str]

    def render(self) -> str:
        a, b = self.keys
        x, y = self.values
        return f"{self.column} ({a}, {b}): {x} / {y}"


def locate(stem: str, phrase: str) -> int:
    term = normalized(phrase.strip("* "))
    if len(term) < 2:
        return -1
    pattern = r"(?<![\w.-])" + re.escape(term) + r"(?![\w-]|\.\w)"
    hits = list(re.finditer(pattern, stem, re.IGNORECASE))
    return hits[0].start() if len(hits) == 1 else -1


@lru_cache(maxsize=384)
def association(stem: str, texts: tuple[str, ...]) -> Association | None:
    query = normalized(stem)
    pairs: set[Association] = set()
    seen: dict[tuple[str, str], set[str]] = defaultdict(set)
    for text in texts:
        previous = ""
        row = ""
        position = -1
        for span in parse(text):
            if not span.header or not span.body.endswith("|"):
                previous = ""
                continue
            labels = cells(span.header)
            fields = cells(span.body)
            index = locate(query, fields[0])
            if index < 0:
                previous = ""
                continue
            matches = [i for i, label in enumerate(labels) if i and locate(query, label) >= 0]
            if len(matches) != 1:
                previous = ""
                continue
            j = matches[0]
            column = labels[j]
            seen[column, fields[0]].add(fields[j])
            if (
                previous == span.header
                and position != index
                and row + "\n" + span.body in text
            ):
                a, b = (cells(row), fields) if position < index else (fields, cells(row))
                if all(0 < len(s) <= 55 for s in (a[j], b[j])):
                    pairs.add(Association(column, (a[0], b[0]), (a[j], b[j])))
            previous = span.header
            row = span.body
            position = index
    if len(pairs) != 1:
        return None
    result = pairs.pop()
    if any(len(seen[result.column, key]) != 1 for key in result.keys):
        return None
    return result
