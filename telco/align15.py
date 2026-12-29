import re
from dataclasses import dataclass

from open_telco_rag.types import SearchResult

from telco.eighth import HEADING
from telco.ground14 import Evidence, authority, entry, glossary
from telco.language14 import normalized
from telco.meaning import VALUE, Measure
from telco.thirteen import bound


@dataclass(frozen=True)
class Pair:
    category: str
    text: str
    source: str
    claim: str


UNSAFE = re.compile(
    r"\b(?:not|except|unless|never|neither|incorrect|false|cannot|instead|without|or|but|if|"
    r"otherwise|only)\b",
    re.IGNORECASE,
)


def clean(value: str) -> str:
    word = value.strip(' ."')
    return (
        ""
        if not word or UNSAFE.search(word) or len(word) > 72 or re.search(r'[?;:\n"|]', word)
        else word
    )


def match(stem: str, e: Evidence) -> str:
    text = stem.strip().removesuffix(".")
    if not e.text or not bound(e.text):
        return ""
    if e.label == "Term":
        head = HEADING.fullmatch(e.text)
        if not head:
            return ""
        desc = normalized(head[2].strip(". "))
        if len(desc.split()) < 4:
            return ""
        for pattern in (
            (
                r"(?:The term |By definition, )?(.+?) (?:refers to|means|denotes|is defined as|is"
                r" the term for) "
            ),
            r"(?:The specification defines |3GPP defines )(.+?) as ",
            r"The definition of (.+?) is ",
        ):
            m = re.fullmatch(pattern + r'"?' + re.escape(desc) + r'"?', text, re.IGNORECASE)
            if m:
                return clean(m[1])
    elif e.label == "Entity":
        predicate = normalized(e.text.partition(" shall ")[2].rstrip("."))
        if not predicate:
            return ""
        m = re.fullmatch(
            r"(?:The |It is the )?([A-Z][A-Z0-9-]{1,14}) (?:that )?(?:shall|must|is required to|is"
            r" responsible for the following action:|has to) " + re.escape(predicate),
            text,
        )
        if m:
            return clean(m[1])
    elif e.label:
        if UNSAFE.search(text):
            return ""
        for pattern in (
            r" (?:is|has a [^,]+? of) (.+)$",
            r" (?:lists|assigns|gives) (.+?) (?:under|to|as) ",
        ):
            hit = re.search(pattern, text, re.IGNORECASE)
            if hit:
                return clean(hit[1])
    return ""


def units(stem: str, hits: list[SearchResult]) -> Pair | None:
    parts = list(VALUE.finditer(stem))
    if len(parts) != 1:
        return None
    m = parts[0]
    proposed = Measure.parse(m[1], m[2])
    query = stem[: m.start()] + "@" + stem[m.end():]
    query = (
        re.sub(
            r"^(?:As specified, |The specification states that |Under the specified conditions, )",
            "",
            query,
            flags=re.IGNORECASE,
        )
        .rstrip(".")
        .strip()
    )
    if (
        len(query) < 14
        or UNSAFE.search(query)
        or re.search(
            r"[@][/+-]|(?:less|more|at least|at most|up to|minimum|maximum|between)\b",
            query,
            re.IGNORECASE,
        )
    ):
        return None
    matches: set[Pair] = set()
    for hit in hits:
        for line in re.split(r"(?<=\.)\s+|\n", hit.text):
            values = list(VALUE.finditer(line))
            if len(values) != 1 or not bound(line):
                continue
            val = values[0]
            key = normalized(line[: val.start()] + "@" + line[val.end():]).strip().rstrip(".")
            if key.casefold() != query.casefold():
                continue
            original = Measure.parse(val[1], val[2])
            if original.dimension != proposed.dimension:
                return None
            value = original.render(m[2])
            if len(value) > 26 or Measure.parse(*value.split()) != original:
                return None
            matches.add(Pair("units", line, value, proposed.render(m[2])))
    return next(iter(matches)) if len(matches) == 1 else None


def align(stem: str, hits: list[SearchResult]) -> Pair | None:
    choices: set[Pair] = set()
    for name, method in (("entity", authority), ("definition", glossary), ("table", entry)):
        e = method(stem, hits)
        val = match(stem, e)
        if val and e.value:
            choices.add(Pair(name, e.text, e.value, val))
    if x := units(stem, hits):
        choices.add(x)
    return next(iter(choices)) if len(choices) == 1 else None
