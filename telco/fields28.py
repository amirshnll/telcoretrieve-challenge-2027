from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.anchor24 import GAP
from telco.binding27 import INTRO, Binding, glossary
from telco.cells24 import association
from telco.claim20 import split_claim
from telco.mapping21 import protected
from telco.meaning import VALUE
from telco.relations import EXCEPT, NEG
from telco.source25 import ORDERED


def slot(q: Question, texts: tuple[str, ...]) -> Binding | None:
    stem, inverted = split_claim(q.question)
    target = INTRO.sub("", stem)
    if inverted or protected(q) or len(GAP.findall(target)) != 1:
        return None
    if not all(VALUE.fullmatch(v) for v in q.options.values()):
        return None
    left, right = GAP.split(target)
    if len((left + right).split()) < 4:
        return None
    matches: dict[str, str] = {}
    for text in texts:
        for raw in text.splitlines():
            line = raw.strip()
            if not line.startswith(left) or not line.endswith(right):
                continue
            start, end = len(left), len(line) - len(right)
            value = line[start:end]
            if VALUE.fullmatch(value):
                matches[value] = line
    if len(matches) != 1:
        return None
    value, body = matches.popitem()
    return Binding("gap", body, value) if value in q.options.values() else None


def field(q: Question, texts: tuple[str, ...]) -> Binding | None:
    stem, inverted = split_claim(q.question)
    if inverted or NEG.search(stem) or EXCEPT.search(stem) or q.options and protected(q):
        return None
    if ORDERED.search(stem):
        pair = association(stem.rstrip(".?"), texts)
        if not pair or any(" / " in v for v in pair.values):
            return None
        values = " / ".join(pair.values)
        if q.options and values not in q.options.values():
            return None
        lines = [f"{k}: {v}" for k, v in zip(pair.keys, pair.values, strict=True)]
        return Binding("rows", "\n".join([pair.column, *lines]), values)
    if q.options:
        return slot(q, texts)
    return glossary(stem, texts)
