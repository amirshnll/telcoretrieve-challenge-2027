import re
from dataclasses import dataclass
from typing import Self

from telco.anchor24 import GAP
from telco.cells24 import locate
from telco.language14 import intent, parse
from telco.match23 import amount, frame, sentences
from telco.scoped import Citation
from telco.spans import cells
from telco.synthesis import DOCUMENT

Facts = tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Need:
    stem: str
    citation: Citation | None
    anchors: tuple[str, ...]
    kind: str

    @classmethod
    def parse(cls, question: str) -> Self:
        ref = parse(question)
        return cls(ref.stem, ref.citation, ref.anchors, intent(ref.stem, {}))

    def accepts(self, doc: str) -> bool:
        m = DOCUMENT.fullmatch(doc)
        if not m:
            return False
        return not self.citation or (
            self.citation.number == f"{m[1]}.{m[2]}" and self.citation.part == (m[3] or "")
        )


def matches(anchor: str, text: str) -> bool:
    return bool(
        re.search(r"(?<![\w.-])" + re.escape(anchor) + r"(?![\w-]|\.\w)", text, re.IGNORECASE)
    )


def table_fields(stem: str, text: str) -> Facts:
    header: tuple[str, ...] = ()
    title = ""
    found: list[tuple[str, str]] = []
    for line in map(str.strip, text.splitlines()):
        if not (line.startswith("|") and line.endswith("|")):
            header = ()
            if line:
                title = line
            continue
        row = cells(line)
        if not re.search(r"\w", line):
            continue
        if not header:
            header = row
            continue
        if len(row) != len(header) or locate(stem, row[0]) < 0:
            continue
        columns = [i for i, col in enumerate(header) if i and locate(stem, col) >= 0]
        if len(columns) == 1 and (value := row[columns[0]]):
            found.append((repr((title, header, row[0], columns[0])), value))
    return tuple(dict.fromkeys(found))


@dataclass(frozen=True)
class Feature:
    anchors: int
    heading: bool
    rows: int
    numeric: bool
    facts: Facts


def inspect(need: Need, text: str) -> Feature:
    anchors = sum(matches(a, text) for a in need.anchors)
    heading = any(
        re.search(
            r"^\s*#{0,6}\s*(?:(?:table|clause|figure|annex)\s+)?"
            + re.escape(a)
            + r"(?![\w-]|\.\w)",
            text,
            re.MULTILINE | re.IGNORECASE,
        )
        for a in need.anchors
    )
    fields = table_fields(need.stem, text) if "|" in text else ()
    facts = list(fields)
    target = need.stem.rpartition("? ")[2].rstrip("?")
    gap = len(GAP.findall(target)) == 1
    claim = amount(GAP.sub("1 ms", target) if gap else target)
    subject = frame(target)
    numeric = False
    if claim or subject:
        for line in sentences((text,)):
            if (
                claim
                and (value := amount(line))
                and value[0] == claim[0]
                and (gap or claim[1].dimension == value[1].dimension)
            ):
                numeric = True
                key = (value[0], value[1].dimension)
                facts.append((repr(key), str(value[1].magnitude.normalize())))
            if subject and (actor := frame(line)) and actor[0] == subject[0]:
                facts.append(actor)
    return Feature(anchors, heading, len({k for k, _ in fields}), numeric, tuple(facts))
