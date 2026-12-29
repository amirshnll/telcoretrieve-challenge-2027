import re
from dataclasses import dataclass

from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.eighth import HEADING
from telco.evidence13 import identifiers
from telco.language14 import normalized
from telco.meaning import NAMES, UNITS, VALUE, Measure, expand, features
from telco.relations import EXCEPT, NEG
from telco.spans import cells, parse


@dataclass(frozen=True)
class Evidence:
    text: str = ""
    value: str = ""
    label: str = ""


def unique(options: set[Evidence]) -> Evidence:
    if len({(x.value, x.label) for x in options}) != 1:
        return Evidence()
    best = min(options, key=lambda x: (len(x.text), x.text))
    return best if best.value and count_tokens(best.text) <= 150 else Evidence()


def semantic(stem: str) -> str:
    expanded = expand(stem)
    names = [
        s
        for s, name in NAMES.items()
        if re.search(r"\b" + re.escape(name) + r"\b", stem) and s not in stem.lower()
    ]
    return " ".join([expanded, *names[:3]])


def present(text: str, value: str) -> bool:
    return bool(
        value.strip()
        and re.search(r"(?<![\w-])" + re.escape(value.strip()) + r"(?![\w-])", text, re.IGNORECASE)
    )


def glossary(stem: str, hits: list[SearchResult]) -> Evidence:
    choices: set[Evidence] = set()
    for hit in hits:
        for m in HEADING.finditer(hit.text):
            desc = normalized(m[2].strip(". "))
            if len(desc) >= 15 and present(stem, desc):
                choices.add(Evidence(m[0], m[1], "Term"))
    return unique(choices)


def authority(stem: str, hits: list[SearchResult]) -> Evidence:
    choices: set[Evidence] = set()
    for hit in hits:
        for m in re.finditer(
            r"(?:^|(?<=\. ))The ([A-Z][A-Z0-9-]{1,14}) shall ([a-z][^|\n]{12,210}?)\.(?=\s|$)",
            hit.text,
            re.MULTILINE,
        ):
            action = normalized(m[2])
            if action.startswith("not ") or not present(stem, action):
                continue
            if re.search(r"\b(?:not|never|cannot)\s+" + re.escape(action), stem, re.IGNORECASE):
                continue
            choices.add(Evidence(m[0], m[1], "Entity"))
    return unique(choices)


def numeric(stem: str, options: dict[str, str], hits: list[SearchResult]) -> Evidence:
    request = " ".join([re.sub(r'"[^"]*\[value\][^"]*"', "", stem), *options.values()])
    wanted = {u for _, u in VALUE.findall(request)}
    if not wanted:
        return Evidence()
    choices: set[Evidence] = set()
    for h in hits:
        for line in re.split(r"(?<=\.)\s+|\n", h.text):
            matches = list(VALUE.finditer(line))
            if len(matches) != 1 or "|" in line:
                continue
            m = matches[0]
            a, b = normalized(line[: m.start()].lstrip()), normalized(line[m.end() :].rstrip(". "))
            if len(a + b) < 12 or b.startswith(("/", "-")):
                continue
            pattern = (
                re.escape(a)
                + r"(?:\[value\]|"
                + VALUE.pattern
                + r"|what value|which of the following values|how many [a-zA-Z]+)"
                + re.escape(b)
            )
            if not re.search(pattern, stem, re.IGNORECASE):
                continue
            original = Measure.parse(m[1], m[2])
            units = [u for u in wanted if UNITS[u][0] == original.dimension]
            if len(units) != 1:
                continue
            value = original.render(units[0])
            if len(value) > 26 or Measure.parse(*value.split()) != original:
                continue
            choices.add(Evidence(line.strip(), value, "Value"))
    return unique(choices)


def entry(stem: str, hits: list[SearchResult]) -> Evidence:
    ids = identifiers(stem)
    if len(ids) != 1:
        return Evidence()
    choices: set[Evidence] = set()
    for h in hits:
        for row in parse(h.text):
            if not row.header or ids != identifiers(row.caption):
                continue
            names, values = cells(row.header), cells(row.body)
            if len(names) != len(values) or not values or not present(stem, values[0]):
                continue
            matches = [i for i, name in enumerate(names) if i and present(stem, name)]
            if len(matches) != 1:
                continue
            i = matches[0]
            choices.add(
                Evidence(f"{row.caption}\n{row.header}\n{row.body}", values[i], names[i])
            )
    return unique(choices)


def focus(stem: str, body: str, budget: int) -> str:
    if (
        "|" in body
        or NEG.search(body)
        or EXCEPT.search(body)
        or re.search(
            r"\b(?:when|unless|however|if|otherwise|but|instead|provided|except|only)\b",
            body,
            re.IGNORECASE,
        )
    ):
        return body
    lines = list(dict.fromkeys(x for x in body.splitlines() if x.strip()))
    target = features(stem)
    if not lines or count_tokens(body) <= budget:
        return body
    best = max(lines, key=lambda s: len(target & features(s)))
    if len(target & features(best)) < 3 or any(
        (target & features(x)) - features(best) or VALUE.search(x) for x in lines if x != best
    ):
        return body
    return best
