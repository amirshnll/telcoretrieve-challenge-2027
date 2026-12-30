import re
from functools import lru_cache

from telco.binding27 import Binding
from telco.evidence22 import scope
from telco.match23 import actor, sentences
from telco.relations import EXCEPT, NEG

PREAMBLE = re.compile(r"^(?:(?:In|During) this (?:procedure )?step, )")
TOKEN = re.compile(r"[+-]?\d+(?:\.\d+)*|[A-Za-z][A-Za-z0-9_-]*")
STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "must",
        "of",
        "on",
        "or",
        "shall",
        "that",
        "the",
        "this",
        "to",
        "with",
    ]
)


def action(stem: str, texts: tuple[str, ...]) -> Binding | None:
    short = PREAMBLE.sub("", stem)
    if short == stem or NEG.search(stem) or EXCEPT.search(stem):
        return None
    short = short[:1].upper() + short[1:]
    result = actor(short, sentences(texts))
    return Binding("actor", *result) if result else None


def anchors(text: str) -> set[str]:
    return {
        t for t in TOKEN.findall(text) if any(c.isdigit() for c in t) or len(t) > 1 and t.isupper()
    }


def terms(text: str) -> set[str]:
    return {t.casefold() for t in TOKEN.findall(text)} - STOP


@lru_cache(maxsize=512)
def restore(stem: str, raw: str, texts: tuple[str, ...]) -> str:
    if "|" in raw or "\n" in raw or raw.endswith((".", "?", "!")):
        return ""
    topic = terms(stem)
    held = terms(raw) & topic
    if len(topic) < 5 or len(held) < 2:
        return ""
    markers = anchors(raw)
    matches = set()
    for line in sentences(texts):
        if not line.endswith(".") or line == raw or len(line) > 240:
            continue
        overlap = terms(line) & topic
        if not held < overlap or len(overlap) * 4 < 3 * len(topic):
            continue
        if not markers <= anchors(line) or not set(scope(raw)) <= set(scope(line)):
            continue
        if len(terms(line) - topic) > len(topic):
            continue
        matches.add(line)
    return next(iter(matches)) if len(matches) == 1 else ""
