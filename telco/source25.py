import re
from dataclasses import dataclass
from functools import lru_cache

from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.anchor24 import GAP, locate_amount
from telco.cells24 import association
from telco.claim20 import split_claim
from telco.language14 import normalized
from telco.mapping21 import protected
from telco.match23 import frame, sentences
from telco.meaning import VALUE
from telco.relations import EXCEPT, NEG
from telco.source22 import GLOSS

SUBJECT = re.compile(
    r"\bwhich (?:network participant|participant|party|entity|node|function|device)\b",
    re.IGNORECASE,
)
ORDERED = re.compile(r"\b(?:respectively|in (?:that )?order|entries for|rows)\b", re.IGNORECASE)
DEFINITION = re.compile(
    r"^(?:which term means|what is the name for|which expression designates|"
    r"which term corresponds to this definition\?|identify the concept defined here\.) ",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Field:
    role: str
    body: str
    value: str


def resolve(role: str, matches: list[tuple[str, str]]) -> Field | None:
    if len({v for _, v in matches}) != 1:
        return None
    text, value = min(matches, key=lambda x: (len(x[0]), x[0]))
    return Field(role, text, value) if value.strip() and text.strip() else None


def subject(stem: str, texts: tuple[str, ...]) -> Field | None:
    if len(SUBJECT.findall(stem)) != 1:
        return None
    claim = frame(SUBJECT.sub("the ENTITY", stem.rstrip("?")))
    if not claim:
        return None
    matches = [
        (line, ref[1])
        for line in sentences(texts)
        if (ref := frame(line)) and ref[0] == claim[0]
    ]
    return resolve("actor", matches)


def definition(stem: str, texts: tuple[str, ...]) -> Field | None:
    if not DEFINITION.match(stem):
        return None
    meaning = DEFINITION.sub("", stem).rstrip("?.")
    matches = [
        (line, g[1])
        for line in sentences(texts)
        if (g := GLOSS.fullmatch(line)) and normalized(g[2]) == meaning
    ]
    return resolve("term", matches)


@lru_cache(maxsize=384)
def ordered(stem: str, texts: tuple[str, ...]) -> Field | None:
    query = stem.rstrip(".?")
    if not ORDERED.search(query) or " and " not in query.casefold():
        return None
    pair = association(query, texts)
    if not pair or any(" / " in v for v in pair.values):
        return None
    return Field("table", pair.render(), " / ".join(pair.values))


def extract(q: Question, texts: tuple[str, ...]) -> Field | None:
    stem, inverted = split_claim(q.question)
    if inverted or NEG.search(stem) or EXCEPT.search(stem) or q.options and protected(q):
        return None
    result = ordered(stem, texts) if any("|" in t for t in texts) else None
    if not q.options:
        return result
    if result is None and GAP.search(stem):
        line = locate_amount(q, texts)
        if line and (value := VALUE.search(line)):
            result = Field("quantity", line, value[0])
    if result is None:
        result = subject(stem, texts) or definition(stem, texts)
    if result and list(q.options.values()).count(result.value) == 1:
        return result
    return None
