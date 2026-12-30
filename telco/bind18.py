import re
from dataclasses import dataclass

from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.eighth import HEADING
from telco.evidence16 import canonical, resolve
from telco.ground14 import present
from telco.meaning import UNITS, VALUE, Measure
from telco.relations import EXCEPT, NEG
from telco.semantic17 import segments
from telco.seventeen import citation, split
from telco.thirteen import bound


@dataclass(frozen=True)
class Evidence:
    text: str
    values: tuple[str, ...]
    role: str


def unique(choices: list[Evidence]) -> Evidence | None:
    if len({(x.role, x.values) for x in choices}) != 1:
        return None
    return min(choices, key=lambda x: len(x.text))


def normalize(s: str) -> str:
    return (
        canonical(s)
        .replace("in the absence of", "without")
        .replace("following receipt of", "after receiving")
        .replace("upon receiving", "on receipt of")
    )


def assignment(stem: str, hits: list[SearchResult]) -> Evidence | None:
    if NEG.search(stem) or EXCEPT.search(stem):
        return None
    target = normalize(stem)
    choices = []
    for h in hits:
        for m in HEADING.finditer(h.text):
            desc = normalize(m[2])
            if len(desc.split()) >= 5 and present(target, desc) and bound(m[0]):
                choices.append(Evidence(m[0], (m[1],), "term"))
        for line in re.split(r"(?<=\.)\s+|\n", h.text):
            line = line.strip()
            rule = re.fullmatch(r"The ([A-Z][A-Z0-9-]{1,14}) shall ([a-z].{12,230})\.", line)
            if not rule or NEG.search(line) or not bound(line):
                continue
            action = normalize(rule[2])
            if len(action.split()) >= 4 and present(target, action):
                choices.append(Evidence(line, (rule[1],), "actor"))
    return unique(choices)


def ordered(stem: str, hits: list[SearchResult]) -> Evidence | None:
    parts = split(stem)
    if not parts or NEG.search(stem) or EXCEPT.search(stem):
        return None
    a, b = (assignment(s, hits) for s in parts)
    if not a or not b or a.role != b.role or a.text == b.text:
        return None
    text = a.text + "\n" + b.text
    return Evidence(text, a.values + b.values, a.role) if bound(text) else None


def column(stem: str, hits: list[SearchResult]) -> Evidence | None:
    found = resolve(stem, hits)
    if found and found.label == "table":
        return Evidence(found.text, (found.value,), "column")
    return None


def citation_id(stem: str, hits: list[SearchResult]) -> Evidence | None:
    text = citation(stem, segments(hits))
    ids = re.findall(r"\b3GPP ((?:TS|TR) \d\d\.\d{3}(?:-\d+)?):", text)
    if len(ids) != 1:
        return None
    return Evidence(text, (ids[0],), "citation")


def quantities(q: ChallengeQuestion, stem: str, hits: list[SearchResult]) -> Evidence | None:
    if NEG.search(stem) or EXCEPT.search(stem):
        return None
    request = list(q.options.values()) if q.options else [stem]
    matches = [VALUE.findall(x) for x in request]
    if any(len(m) != 1 for m in matches):
        return None
    units = {m[0][1] for m in matches}
    if len(units) != 1:
        return None
    unit = next(iter(units))
    target = normalize(VALUE.sub(" ", stem))
    choices = []
    for h in hits:
        for s in re.split(r"(?<=\.)\s+|\n", h.text):
            line = s.strip()
            values = list(VALUE.finditer(line))
            if len(values) != 1 or "|" in line or not bound(line):
                continue
            match = values[0]
            before, _, after = line.partition(match[0])
            if after.lstrip().startswith(("/", "-")):
                continue
            a, b = normalize(before), normalize(after)
            if len((a + " " + b).split()) < 4:
                continue
            if not present(target, (a + " " + b).strip()):
                continue
            source = Measure.parse(match[1], match[2])
            if source.dimension != UNITS[unit][0]:
                continue
            amount = source.render(unit)
            if len(amount) > 26 or Measure.parse(*amount.split()) != source:
                continue
            choices.append(Evidence(line, (amount,), "quantity"))
    return unique(choices)
