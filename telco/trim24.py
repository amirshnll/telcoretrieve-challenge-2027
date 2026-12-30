import re
from difflib import SequenceMatcher

from open_telco_rag.challenge.tokens import count_tokens

from telco.evidence22 import CONDITION
from telco.nineteen import QUALIFIER
from telco.relations import EXCEPT, NEG

BOUND = re.compile(
    r"\b(?:at least|at most|more|less|than|minimum|maximum|between|instead|"
    r"or|and|but|nor|either|otherwise|within|above|below|under|cannot|"
    r"always|every|all|none|prior|until|each|can|should|will|per)\b",
    re.IGNORECASE,
)
CODE = re.compile(r"[A-Z]{2,}|[0-9]|[<=>%±/]|[a-z][A-Z]")
NUMBER = re.compile(r"[+-]?\d+(?:[.,]\d+)*\s*(?:[a-zA-Zµ%]+)?")


def important(word: str) -> bool:
    return any(p.search(word) for p in (CODE, BOUND, CONDITION, NEG, EXCEPT, QUALIFIER))


def preserve(old: str, new: str) -> bool:
    if NUMBER.findall(old) != NUMBER.findall(new):
        return False
    return [w for w in old.split() if important(w)] == [
        w for w in new.split() if important(w)
    ]


def compact(body: str) -> str:
    if "|" in body or "\n" not in body:
        return body
    rows = body.splitlines()
    result: list[str] = []
    for line in rows:
        if not result or line != result[-1]:
            result.append(line)
    return "\n".join(result)


def fragments(stem: str, body: str) -> str:
    if "|" in body or "\n" in body or len(body.split()) < 9:
        return body
    words = body.split()
    matcher = SequenceMatcher(None, words, stem.split(), autojunk=False)
    keep = [True] * len(words)
    for start, _, size in matcher.get_matching_blocks():
        if size < 6:
            continue
        end = start + size
        for i in range(start + 1, end - 1):
            if not important(words[i]) and not re.search(r"[,;:!?]", words[i]):
                keep[i] = False
    result: list[str] = []
    i = 0
    while i < len(words):
        j = i
        while j < len(words) and not keep[j]:
            j += 1
        if j - i >= 4:
            result.append("…")
            i = j
        else:
            result.append(words[i])
            i += 1
    short = " ".join(result)
    if preserve(body, short) and count_tokens(short) < count_tokens(body):
        return short
    return body
