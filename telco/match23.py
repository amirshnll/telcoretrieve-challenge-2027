import re
from functools import lru_cache

from telco.language14 import normalized
from telco.meaning import VALUE, Measure

Match = tuple[str, str, str]
MODAL = re.compile(r"\b(?:shall|must|has to|is required to|has an obligation to)\b")
SUBJECT = re.compile(r"(?:^|, )the ([A-Z][A-Z0-9-]{1,14}) shall (.{12,})$")
RECAST = re.compile(
    r"The entity responsible for this action is the ([A-Z][A-Z0-9-]{1,14})\. Action: (.+)"
)
INTRO = re.compile(
    r"^(?:According to the standard, |The specification states that |"
    r"Under the specified conditions, |For the specified case, |Evaluate this claim\. )"
)


def canonical(text: str) -> str:
    s = INTRO.sub("", " ".join(normalized(text).strip().rstrip(".").split()))
    if match := RECAST.fullmatch(s):
        s = f"The {match[1]} shall {match[2]}"
    return MODAL.sub("shall", re.sub("^The ", "the ", s))


@lru_cache(maxsize=256)
def sentences(texts: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        line.strip()
        for text in texts
        for line in re.split(r"(?<=\.)\s+(?=[A-Z])|\n", text)
        if "|" not in line and 16 <= len(line.strip()) <= 300
    )


def frame(text: str) -> tuple[str, str] | None:
    s = canonical(text)
    m = SUBJECT.search(s)
    if not m or len(MODAL.findall(s)) != 1 or len(m[2].split()) < 3:
        return None
    if m.start() and not re.match(r"^(If|When|After|Before|Unless|Upon|Once|During) ", s):
        return None
    return s[: m.start(1)] + "@" + s[m.end(1):], m[1]


def actor(stem: str, lines: tuple[str, ...]) -> Match | None:
    claim = frame(stem)
    if not claim:
        return None
    matches: dict[str, str] = {}
    for line in lines:
        if MODAL.search(line) and (ref := frame(line)) and ref[0] == claim[0]:
            matches.setdefault(ref[1], line)
    if len(matches) != 1:
        return None
    expected, evidence = next(iter(matches.items()))
    return evidence, expected, claim[1]


def amount(text: str) -> tuple[str, Measure, str] | None:
    s = canonical(text)
    values = list(VALUE.finditer(s))
    if len(values) != 1 or re.search(r"\d\s*(?:-|to|/|±)\s*\d", s):
        return None
    value = values[0]
    if s[value.end():].lstrip().startswith(("/", "-", "±")):
        return None
    name = s[: value.start()] + "@" + s[value.end():]
    if len(name.split()) < 5:
        return None
    return name, Measure.parse(value[1], value[2]), value[2]


def quantity(stem: str, lines: tuple[str, ...]) -> Match | None:
    claim = amount(stem)
    if not claim:
        return None
    key, proposed, unit = claim
    matches: dict[Measure, str] = {}
    for line in lines:
        if (ref := amount(line)) and ref[0] == key:
            matches.setdefault(ref[1], line)
    if len(matches) != 1:
        return None
    expected, evidence = next(iter(matches.items()))
    if expected.dimension != proposed.dimension:
        return None
    return evidence, expected.render(unit), proposed.render(unit)
