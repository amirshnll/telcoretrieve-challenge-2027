import re
from dataclasses import dataclass

from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.anchor24 import GAP, locate_amount
from telco.cells24 import association
from telco.claim20 import split_claim
from telco.language14 import normalized
from telco.mapping21 import protected
from telco.match23 import actor, quantity, sentences
from telco.meaning import VALUE
from telco.relations import EXCEPT, NEG
from telco.source22 import GLOSS
from telco.source25 import ORDERED


@dataclass(frozen=True)
class Binding:
    role: str
    body: str
    expected: str
    claimed: str = ""


DEFINITION = re.compile(
    r'^(?:(?:the )?(?:expression|term|designation) )?"?([a-z][\w /()-]{1,48}?)"? '
    r"(?:means|denotes|refers to|is the name given to) (.+)$",
    re.IGNORECASE,
)
INTRO = re.compile(
    r"^(?:(?:select|identify|supply|enter|choose|what|which)\b[^.…?]{1,80}[.?]\s+)", re.IGNORECASE
)


def glossary(stem: str, texts: tuple[str, ...]) -> Binding | None:
    match = DEFINITION.fullmatch(normalized(stem).rstrip("."))
    if not match:
        return None
    references = {
        m[1]: line
        for line in sentences(texts)
        if (m := GLOSS.fullmatch(line)) and normalized(m[2]) == match[2]
    }
    if len(references) != 1:
        return None
    term, line = next(iter(references.items()))
    return Binding("term", line, term, match[1])


def numeric_gap(q: Question, texts: tuple[str, ...]) -> Binding | None:
    stem, inverted = split_claim(q.question)
    if inverted or protected(q) or len(GAP.findall(stem)) != 1:
        return None
    target = INTRO.sub("", stem)
    line = locate_amount(Question(q.id, target, q.options), texts)
    if not line or not (value := VALUE.search(line)):
        return None
    if list(q.options.values()).count(value[0]) != 1:
        return None
    return Binding("gap", line, value[0])


def bind(q: Question, texts: tuple[str, ...]) -> Binding | None:
    stem, inverted = split_claim(q.question)
    if inverted or EXCEPT.search(stem) or NEG.search(stem) or q.options and protected(q):
        return None
    if ORDERED.search(stem) and any("|" in line for line in texts):
        pair = association(stem.rstrip(".?"), texts)
        if pair and all(" / " not in v for v in pair.values):
            expected = " / ".join(pair.values)
            if not q.options or list(q.options.values()).count(expected) == 1:
                return Binding("rows", pair.render(), expected)
    if q.options:
        return numeric_gap(q, texts)
    lines = sentences(texts)
    if number := quantity(stem, lines):
        return Binding("quantity", *number)
    if name := actor(stem, lines):
        return Binding("actor", *name)
    return glossary(stem, texts)
