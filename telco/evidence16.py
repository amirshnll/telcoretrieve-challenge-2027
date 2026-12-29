import re
from collections.abc import Callable
from dataclasses import dataclass

from open_telco_rag.types import SearchResult

from telco.candidates import Reference
from telco.compression import terms
from telco.eighth import HEADING
from telco.evidence13 import identifiers
from telco.ground14 import Evidence, present
from telco.language14 import SUFFIX, normalized, parse
from telco.meaning import NAMES, matcher
from telco.relations import EXCEPT, NEG
from telco.spans import cells
from telco.spans import parse as spans
from telco.thirteen import bound

SYNONYMS = {
    **NAMES,
    "transmit": "send",
    "transmitted": "sent",
    "inform": "notify",
    "must": "shall",
    "prior to": "before",
    "in order to": "to",
    "upon receiving": "on receipt of",
    "is required to": "shall",
    "has to": "shall",
    "serves to": "is used to",
    "is made up of": "consists of",
}
LEXICON = matcher(SYNONYMS)
UNSAFE = re.compile(
    r"\b(?:except|unless|if|otherwise|only|neither|cannot|provided that|but|however|instead)\b",
    re.IGNORECASE,
)


def canonical(text: str) -> str:
    def replace(m: re.Match[str]) -> str:
        return SYNONYMS[re.sub(r"[\s-]+", " ", m[0].lower())]

    return " ".join(LEXICON.sub(replace, normalized(text)).lower().split()).strip(".?! ")


def query(text: str) -> str:
    ref = parse(text)
    suffix = SUFFIX.search(normalized(text))
    if not ref.citation or not suffix or not ref.stem:
        return text
    clean = f"{ref.stem} (According to 3GPP {suffix[1]})"
    return clean if Reference.parse(clean).citation == ref.citation else text


@dataclass(frozen=True)
class Search:
    source: Callable[[str], list[SearchResult]]

    def __call__(self, text: str) -> list[SearchResult]:
        return self.source(query(text))


def resolve(stem: str, hits: list[SearchResult]) -> Evidence | None:
    if NEG.search(stem) or EXCEPT.search(stem) or UNSAFE.search(stem):
        return None
    target = canonical(stem)
    ids = identifiers(stem)
    matches: dict[tuple[str, str, str], Evidence] = {}
    for h in hits:
        for row in spans(h.text):
            if not row.header or ids and identifiers(row.caption) != ids:
                continue
            columns, values = cells(row.header), cells(row.body)
            if (
                len(columns) != len(values)
                or not values
                or len(values[0]) < 3
                or not present(stem, values[0])
            ):
                continue
            fields = [i for i, name in enumerate(columns) if i and name and present(stem, name)]
            if len(fields) != 1:
                continue
            i = fields[0]
            text = f"{row.header}\n{row.body}"
            if ids:
                text = row.caption + "\n" + text
            matches[(columns[i], values[0], values[i])] = Evidence(text, values[i], "table")
        if ids:
            continue
        for match in HEADING.finditer(h.text):
            desc = canonical(match[2])
            if len(desc.split()) >= 5 and present(target, desc):
                matches["term", desc, match[1]] = Evidence(match[0], match[1], "definition")
        for line in re.split(r"(?<=\.)\s+|\n", h.text):
            m = re.fullmatch(r"The ([A-Z][A-Z0-9-]{1,14}) shall ([a-z].{15,200})\.", line.strip())
            if not m or UNSAFE.search(line) or NEG.search(line):
                continue
            act = canonical(m[2])
            if len(act.split()) >= 4 and present(target, act):
                matches["actor", act, m[1]] = Evidence(line.strip(), m[1], "entity")
    if len(matches) != 1:
        return None
    e = next(iter(matches.values()))
    return e if e.value and bound(e.text) else None


FILLER = {
    "which",
    "what",
    "how",
    "long",
    "many",
    "where",
    "when",
    "following",
    "according",
    "specification",
    "specified",
    "defined",
    "does",
    "there",
    "value",
    "correct",
    "given",
    "name",
    "would",
    "shall",
    "could",
    "number",
    "used",
    "statement",
    "true",
    "false",
}


def excerpt(stem: str, hits: list[SearchResult]) -> str:
    if NEG.search(stem) or UNSAFE.search(stem) or identifiers(stem):
        return ""
    target = {x for x in terms(canonical(stem)) - FILLER if not x.isdigit()}
    if len(target) < 4:
        return ""
    choices: dict[str, tuple[float, str]] = {}
    for h in hits:
        for line in re.split(r"(?<=\.)\s+|\n", h.text):
            text = line.strip()
            if (
                "|" in text
                or not text.endswith(".")
                or not bound(text)
                or UNSAFE.search(text)
                or NEG.search(text)
            ):
                continue
            key = canonical(text)
            words = terms(key) - FILLER
            common = len(target & words)
            if common < 4 or common / len(target) < 0.86:
                continue
            score = common / len(target) + 0.25 * common / len(words)
            choices[key] = (score, text)
    ranked = sorted(choices.values(), reverse=True)
    if not ranked or len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.10:
        return ""
    return ranked[0][1]
