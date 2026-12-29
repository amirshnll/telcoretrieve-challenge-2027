import re

from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.eighth import HEADING, QUALIFIER
from telco.meaning import features, measures
from telco.reason import FRAME, content, expand_units
from telco.rowmatch import resolve
from telco.selective import boundary
from telco.spans import cells, parse
from telco.tabular import TABLE

RATE = re.compile(r"\b(?:switch\w*|chang\w*|adapt\w*|command\w*)\b", re.IGNORECASE)
ROLE = re.compile(
    r"(?<![\d.])(\d+(?:\.\d+)?)\s*(ms|us|s)\s+(?:speech |radio |audio )?(sub[ -]?frame|frame)s?\b",
    re.IGNORECASE,
)
NEG = re.compile(
    r"\b(?:no|never|not|cannot|neither|incorrect|false|impossible|without|prohibit\w*)\b",
    re.IGNORECASE,
)
EXCEPT = re.compile(
    r"\b(?:except|unless|excluding|otherwise|only if|other than|provided that)\b", re.IGNORECASE
)


def logic(q: str) -> str:
    if EXCEPT.search(q):
        return "Apply the exception to its condition."
    op = boundary(q)
    if op:
        return f"Check the bound {op}."
    if re.search(r"\b(?:shall|must|may|should)\s+not\b", q, re.IGNORECASE):
        return "Check obligation versus prohibition."
    negatives = NEG.findall(q)
    if len(negatives) == 1 and re.search(
        r"\b(?:(?:is|does|do|are|did|was) not|it is incorrect to)\b", q, re.IGNORECASE
    ):
        return "Test the positive claim, then invert once."
    if negatives:
        return "Check negation scope."
    return ""


def secondary(q: str) -> bool:
    return bool(FRAME.search(q) and RATE.search(q))


def roles(q: str, hits: list[SearchResult]) -> str:
    targets = {re.sub(r"[ -]", "", w.lower()) for w in FRAME.findall(q)}
    if len(targets) != 1:
        return ""
    target = next(iter(targets))
    best = 0
    selected: set[str] = set()
    for hit in hits:
        entries = list(parse(hit.text))
        for i, s in enumerate(entries):
            if s.table:
                continue
            matches = [
                m
                for m in ROLE.finditer(expand_units(s.body))
                if re.sub(r"[ -]", "", m[3].lower()) == target
            ]
            if len(matches) != 1 or secondary(q) and not RATE.search(s.body):
                continue
            score = len(features(s.body) & content(q))
            if score < 2 and not secondary(q):
                continue
            m = matches[0]
            text = s.body
            if i + 1 < len(entries) and QUALIFIER.search(entries[i + 1].body):
                text += "\n" + entries[i + 1].body
            if QUALIFIER.search(s.body) and i:
                text = entries[i - 1].body + "\n" + text
            text += f"\nOne {target} lasts {m[1]} {m[2]}."
            if count_tokens(text) > 150:
                continue
            if score > best:
                best = score
                selected.clear()
            if score == best:
                selected.add(text)
    return next(iter(selected)) if len(selected) == 1 else ""


def gloss(q: str, hits: list[SearchResult]) -> str:
    options = set()
    for h in hits:
        for m in HEADING.finditer(h.text):
            term, desc = m.groups()
            if len(term) < 4 or len(desc) < 12:
                continue
            exact = desc.strip(". ").casefold() in q.casefold()
            named = re.search(r"(?<![\w-])" + re.escape(term) + r"(?![\w-])", q, re.IGNORECASE)
            if (exact or named and len(content(q) & features(desc)) >= 1) and count_tokens(
                m[0]
            ) <= 150:
                options.add((int(exact), m[0]))
    best = max((k for k, _ in options), default=0)
    choices = [v for k, v in options if k == best]
    return choices[0] if len(choices) == 1 else ""


def table(q: str, hits: list[SearchResult]) -> str:
    ids = {t.casefold() for t in TABLE.findall(q)}
    if len(ids) != 1:
        return ""
    first = resolve(q, hits)
    if first:
        refs = {t.casefold() for t in TABLE.findall(first.splitlines()[-1])} - ids
        if len(refs) == 1:
            other = next(iter(refs))
            cited = [h for h in hits if other in {v.casefold() for v in TABLE.findall(h.text)}]
            extra = resolve(TABLE.sub("Table " + other, q), cited)
            if (
                extra
                and other in {v.casefold() for v in TABLE.findall(extra)}
                and count_tokens(first + "\n" + extra) <= 150
            ):
                return first + "\n" + extra
        return first
    wanted = measures(expand_units(q))
    if not wanted:
        return ""
    options = set()
    for h in hits:
        for span in parse(h.text):
            if not (
                span.table
                and span.header
                and ids & {t.casefold() for t in TABLE.findall(span.caption)}
            ):
                continue
            header, row = cells(span.header), cells(span.body)
            indices = [i for i, label in enumerate(header) if i and measures(label) & wanted]
            if len(indices) != 1 or len(header) != len(row):
                continue
            if not features(row[0]) & features(q):
                continue
            body = f"{span.caption}\n{span.header}\n{span.body}"
            if count_tokens(body) > 150:
                j = indices[0]
                body = f"{span.caption}\n{header[j]} | {row[0]} | {row[j]}"
            if count_tokens(body) <= 150:
                options.add(body)
    return next(iter(options)) if len(options) == 1 else ""
