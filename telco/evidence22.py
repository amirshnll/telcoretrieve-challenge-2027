import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from open_telco_rag.types import SearchResult

from telco.diagnose import DATABASE
from telco.language14 import intent, normalized, parse
from telco.meaning import VALUE
from telco.relations import EXCEPT, NEG
from telco.scoped import Standard
from telco.spans import cells
from telco.spans import parse as spans
from telco.trial21 import Search

CONDITION = re.compile(
    r"\b(if|when|unless|except|after|before|upon|once|during|otherwise|only|without|provided)\b",
    re.IGNORECASE,
)
MODAL = re.compile(r"\b(?:shall|must|has to|is required to)\b", re.IGNORECASE)


def form(s: str) -> str:
    return " ".join(re.findall(r"[\w.-]+", normalized(s).casefold().rstrip(".?")))


def position(q: str, phrase: str) -> int:
    text = normalized(phrase).strip("* ")
    if len(text) < 3:
        return -1
    match = re.search(r"(?<![\w-])" + re.escape(text) + r"(?![\w-])", q, re.IGNORECASE)
    return match.start() if match else -1


def table(stem: str, passages: list[str]) -> str:
    q = normalized(stem)
    found: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for passage in passages:
        for span in spans(passage):
            if not span.header or not span.body.endswith("|"):
                continue
            row, labels = cells(span.body), cells(span.header)
            if len(row) != len(labels) or position(q, row[0]) < 0:
                continue
            for name, v in zip(labels[1:], row[1:], strict=True):
                if position(q, name) >= 0 and name != row[0] and 0 < len(v) <= 55:
                    found[name][row[0]].add(v)
    if len(found) != 1:
        return ""
    name, data = next(iter(found.items()))
    if len(data) > 2 or any(len(s) != 1 for s in data.values()):
        return ""
    keys = sorted(data, key=lambda x: position(q, x))
    if len(keys) == 2 and len({position(q, k) for k in keys}) != 2:
        return ""
    return name + ": " + "; ".join(k + " = " + next(iter(data[k])) for k in keys)


def scope(s: str) -> tuple[str, ...]:
    return tuple(CONDITION.findall(s.casefold())) + tuple(NEG.findall(s.casefold()))


def numeric(stem: str, lines: list[str]) -> str:
    words = set(form(VALUE.sub(" ", stem)).split())
    matches = {}
    for s in lines:
        amounts = list(VALUE.finditer(s))
        if len(amounts) != 1 or scope(s) != scope(stem):
            continue
        terms = set(form(VALUE.sub(" ", s)).split())
        if len(terms) >= 5 and terms <= words and len(terms) >= len(words) * 0.55:
            matches[form(s)] = s
    return next(iter(matches.values())) if len(matches) == 1 else ""


def rule(stem: str, lines: list[str]) -> str:
    matches = {}
    for s in lines:
        if scope(stem) != scope(s):
            continue
        pair = MODAL.split(s, 1)
        if len(pair) != 2 or len(pair[1].split()) < 3:
            continue
        head, tail = pair
        body = form(stem)
        trigger = head.partition(",")[0] if "," in head else ""
        if trigger and form(trigger) not in body:
            continue
        if form(tail) in body and len(form(tail)) >= 15:
            matches[form(s)] = s
    return next(iter(matches.values())) if len(matches) == 1 else ""


@lru_cache(maxsize=256)
def select(stem: str, texts: tuple[str, ...]) -> tuple[str, str]:
    if any("|" in t for t in texts) and (row := table(stem, list(texts))):
        return "table", row
    lines = [
        line.strip()
        for t in texts
        for line in re.split(r"(?<=\.)\s+|\n", t)
        if "|" not in line and 20 <= len(line.strip()) <= 260
    ]
    if amount := numeric(stem, lines):
        return "numeric", amount
    if (CONDITION.search(stem) or MODAL.search(stem) or EXCEPT.search(stem)) and (
        clause := rule(stem, lines)
    ):
        return "rule", clause
    return "base", ""


def augment(hits: list[SearchResult], extra: list[SearchResult]) -> list[SearchResult]:
    ids = {x.doc_id for x in hits}
    result = hits.copy()
    for x in extra:
        if x.doc_id not in ids and x.doc_id.startswith("Rel-19/"):
            result.append(x)
            ids.add(x.doc_id)
    return result


@dataclass(frozen=True)
class Search22:
    base: Search

    def __call__(self, query: str) -> list[SearchResult]:
        hits = self.base(query)
        ref = parse(query)
        stem = ref.stem
        if not ref.citation or (
            intent(stem, {}) not in ("table", "numeric", "condition", "sequence", "normative")
            and not CONDITION.search(stem)
        ):
            return hits
        if select(stem, tuple(x.text for x in hits))[1]:
            return hits
        more = Standard(DATABASE, ref.citation).sparse(stem)
        combined = augment(hits, more[:8])
        return combined if select(stem, tuple(x.text for x in combined))[1] else hits
