import re
from dataclasses import dataclass

from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.meaning import VALUE, measures
from telco.spans import Span, cells, parse
from telco.tabular import TABLE


def canonical(s: str) -> str:
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s.strip("*_ ").casefold())
    return re.sub(r"\s*-\s*", "-", " ".join(s.split()))


def key_score(key: str, query: str) -> int:
    k = canonical(key)
    if not k or k in {"n/a", "-", "reserved", "..."}:
        return 0
    quotes = [canonical(x) for x in re.findall(r'"([^"]+)"', query)]
    if quotes and k == quotes[0]:
        return 8
    if VALUE.fullmatch(key.strip()) and measures(key) & measures(query):
        return 7
    if len(k) < 3 or not re.search("[a-z]", k):
        return 0
    if re.search(r"(?<![\w-])" + re.escape(k) + r"(?![\w-])", canonical(query)):
        return 6
    return 0


@dataclass(frozen=True)
class Match:
    score: int
    span: Span

    def compact(self, limit: int) -> str:
        for lines in (
            (self.span.caption, self.span.header, self.span.body),
            (self.span.header, self.span.body),
        ):
            text = "\n".join(s for s in lines if s)
            if count_tokens(text) <= limit:
                return text
        return ""


def resolve(query: str, hits: list[SearchResult], limit: int = 150) -> str:
    tables = {t.casefold() for t in TABLE.findall(query)}
    if len(tables) != 1:
        return ""
    candidates: dict[str, Match] = {}
    for doc in hits:
        for s in parse(doc.text):
            if not s.header or not s.body.endswith("|"):
                continue
            captions = {t.casefold() for t in TABLE.findall(s.caption)}
            if captions and not tables & captions:
                continue
            row = cells(s.body)
            header = cells(s.header)
            if len(row) != len(header) or len(row) < 2:
                continue
            key_query = query
            for name in header[1:]:
                key_query = key_query.replace(chr(34) + name + chr(34), chr(32))
            score = key_score(row[0], key_query)
            if not score:
                continue
            if captions:
                score += 4
            if any(len(c) > 2 and canonical(c) in canonical(query) for c in header[1:]):
                score += 1
            if not captions and score < 7:
                continue
            code = canonical(s.body)
            if code not in candidates or candidates[code].score < score:
                candidates[code] = Match(score, s)
    ranked = sorted(candidates.values(), key=lambda m: -m.score)
    if not ranked or len(ranked) > 1 and ranked[0].score == ranked[1].score:
        return ""
    return ranked[0].compact(limit)
