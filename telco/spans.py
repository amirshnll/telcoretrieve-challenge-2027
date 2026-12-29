import re
from collections.abc import Iterator
from dataclasses import dataclass

LABELS = frozenset(
    {
        "name",
        "attribute",
        "attribute name",
        "presence",
        "p",
        "cardinality",
        "data type",
        "type",
        "description",
        "value",
        "parameter",
        "field",
        "information element",
        "applicability",
        "unit",
        "condition",
        "reference",
        "range",
        "ie",
    }
)
DIVIDER = re.compile(r"\|[- :|]+\|")
ITEM = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
SENTENCE = re.compile(r"(?<!\bi\.e\.)(?<!\be\.g\.)(?<!\bRec\.)(?<=[.!?])\s+(?=[A-Z])")


def cells(line: str) -> tuple[str, ...]:
    return tuple(s.strip() for s in re.split(r"(?<!\\)\|", line[1:-1]))


def normalized(text: str) -> str:
    clean = re.sub(r"^[-*+]\s+", "", text.strip())
    clean = re.sub(r"\s+\[\d+\]$", "", clean)
    return " ".join(clean.split()).rstrip(". ")


def near(left: str, right: str) -> bool:
    return normalized(left) == normalized(right)


@dataclass(frozen=True)
class Span:
    body: str
    header: str = ""
    caption: str = ""

    @property
    def table(self) -> bool:
        return self.body.startswith("|")


def parse(text: str) -> Iterator[Span]:
    lines = [s.strip() for s in text.splitlines()]
    heading = title = header = lead = ""
    for i, line in enumerate(lines):
        if line.startswith("|"):
            if not re.search(r"\w", line):
                continue
            if line.endswith("|"):
                names = cells(line)
                divider = i + 1 < len(lines) and bool(DIVIDER.fullmatch(lines[i + 1]))
                known = sum(s.lower().strip("* ") in LABELS for s in names)
                if divider or (not header and known >= 2 and known * 2 >= len(names)):
                    header = line
                    continue
                valid = header if header and len(cells(header)) == len(names) else ""
                yield Span(line, valid, title or heading)
            else:
                yield Span(line, "", title or heading)
            continue
        if not line:
            header = ""
            continue
        header = ""
        title = ""
        if re.match(r"^table\s+(?:\d|[A-Z]\.)", line.lstrip("*# "), re.IGNORECASE):
            title = line
            lead = ""
            continue
        if re.match(r"^#{1,6}\s+", line):
            heading = line
            lead = ""
            continue
        if not ITEM.match(line):
            lead = ""
        if line.endswith(":") and i + 1 < len(lines) and ITEM.match(lines[i + 1]):
            lead = line
            continue
        if not re.search(r"\w", line):
            continue
        caption = "\n".join(s for s in (heading, lead) if s)
        for sentence in SENTENCE.split(line):
            yield Span(sentence, "", caption)
