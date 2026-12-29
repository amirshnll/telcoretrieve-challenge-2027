import re
from dataclasses import dataclass

from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.evidence11 import parts
from telco.meaning import VALUE, equivalents
from telco.polarity import QUOTED, bind
from telco.rowmatch import canonical
from telco.spans import cells, parse
from telco.synthesis import NUMBER
from telco.tabular import TABLE


def identifiers(text: str) -> list[str]:
    return [
        m[1].casefold() for m in TABLE.finditer(text) if not re.match(r"[.-]\w", text[m.end() :])
    ]


@dataclass(frozen=True)
class Column:
    state: str
    value: str = ""
    text: str = ""
    name: str = ""

    @classmethod
    def find(cls, q: str, hits: list[SearchResult]) -> "Column":
        tables = identifiers(q)
        args = re.findall(r'"([^"]+)",\s*column "([^"]+)"', q, re.IGNORECASE)
        args.extend(
            (key, col)
            for col, key in re.findall(r'"([^"]+)" entry for "([^"]+)"', q, re.IGNORECASE)
        )
        if len(tables) != 1 or len(args) != 1:
            return cls("missing")
        key, col = args[0]
        rows: dict[int, dict[str, str]] = {0: {}, 1: {}}
        for h in hits:
            for s in parse(h.text):
                if not s.header:
                    continue
                captions = identifiers(s.caption)
                if captions and captions != tables:
                    continue
                if TABLE.search(s.caption) and not captions:
                    continue
                names = [canonical(x) for x in cells(s.header)]
                values = cells(s.body)
                if (
                    len(names) != len(values)
                    or not values
                    or canonical(values[0]) != canonical(key)
                    or names.count(canonical(col)) != 1
                ):
                    continue
                i = names.index(canonical(col))
                if not i or not values[i]:
                    continue
                text = "\n".join(x for x in (s.caption if captions else "", s.header, s.body) if x)
                rows[int(bool(captions))].setdefault(values[i], text)
        best = rows[1] or rows[0]
        if len(best) > 1:
            return cls("conflict")
        if not best:
            return cls("missing")
        value, text = next(iter(best.items()))
        return cls("scoped" if rows[1] else "unscoped", value, text, col)


def span(stem: str, hits: list[SearchResult]) -> str:
    gaps = [x for x in QUOTED.findall(stem) if x.count("[value]") == 1]
    if len(gaps) != 1 or len(gaps[0]) < 20:
        return ""
    left, right = gaps[0].split("[value]")
    pattern = re.compile(re.escape(left) + r"(\d+(?:\.\d+)?\s*[A-Za-zµ%]+)" + re.escape(right))
    matches = {
        m[0]
        for h in hits
        for m in pattern.finditer(h.text)
        if VALUE.fullmatch(m[1]) or NUMBER.fullmatch(m[1])
    }
    return next(iter(matches)) if len(matches) == 1 else ""


def measure(stem: str, hits: list[SearchResult], options: dict[str, str]) -> str:
    text = span(stem, hits)
    if not text:
        return ""
    request = " ".join(
        [QUOTED.sub(lambda m: "" if "[value]" in m[0] else m[0], stem), *options.values()]
    )
    gap = next(x for x in QUOTED.findall(stem) if "[value]" in x)
    left, right = gap.split("[value]")
    original = text[len(left) : len(text) - len(right)]
    more = equivalents(original, request)
    return text + ("\n" + more if more else "")


def pair_context(stem: str, hits: list[SearchResult]) -> tuple[str, str] | None:
    pieces = parts(stem)
    if not pieces:
        return None
    choices = set()
    for doc in {h.doc_id.split("::")[0] for h in hits}:
        group = [h for h in hits if h.doc_id.split("::")[0] == doc]
        pair = []
        for piece in pieces:
            if TABLE.search(piece):
                found = Column.find(piece, group)
                if found.state != "scoped":
                    break
                text = found.text
            else:
                text = bind(piece, [h.text for h in group])
            if not text:
                break
            pair.append(text)
        if len(pair) == 2 and pair[0] != pair[1] and count_tokens("\n".join(pair)) <= 150:
            choices.add((pair[0], pair[1]))
    return next(iter(choices)) if len(choices) == 1 else None
