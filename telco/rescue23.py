import re

from open_telco_rag.challenge.tokens import count_tokens

from telco.compression import terms
from telco.language14 import normalized
from telco.relations import EXCEPT, NEG

MEASURE = re.compile(r"[+-]?\d+(?:\.\d+)?\s*[A-Za-zµ%][\w%-]*(?:/\d+ [a-zA-Z]+)?")
UNSAFE = re.compile(
    r"\b(?:between|either|approximately)\b|\d\s*(?:or|to|[-/])\s*\d", re.IGNORECASE
)


def literal(option: str, text: str) -> bool:
    value = re.escape(normalized(option).strip()).replace(r"\ ", r"\s+")
    pattern = r"(?<![\w.+/,-])" + value + r"(?![\w/])"
    return bool(re.search(pattern, normalized(text)))


def bound(text: str) -> str:
    s = text.lower()
    low = bool(re.search(r"\b(?:minimum|min|at least|lower bound)\b", s))
    high = bool(re.search(r"\b(?:maximum|max|up to|at most|upper bound)\b", s))
    if low and high:
        return "mixed"
    return "low" if low else "high" if high else ""


def recover(
    stem: str, options: tuple[str, ...], current: str, lines: tuple[str, ...]
) -> str:
    if (
        len(options) < 2
        or NEG.search(stem)
        or EXCEPT.search(stem)
        or any(not MEASURE.fullmatch(v) or literal(v, current) for v in options)
    ):
        return ""
    focus = terms(stem) - {"according", "specification", "specified", "given", "maximum", "minimum"}
    matches: dict[str, list[tuple[int, str]]] = {}
    for line in lines:
        if NEG.search(line) or EXCEPT.search(line) or UNSAFE.search(line):
            continue
        if bound(line) == "mixed" or bound(stem) and bound(line) != bound(stem):
            continue
        common = len(focus & terms(line))
        if common < max(3, len(focus) * 0.45):
            continue
        for v in options:
            if literal(v, line):
                matches.setdefault(v, []).append((common, line))
    if len(matches) != 1:
        return ""
    value, group = next(iter(matches.items()))
    _, text = min(group, key=lambda x: (-x[0], len(x[1]), x[1]))
    end = text.index(value) + len(value) if value in text else len(text)
    if count_tokens(text) > 40 and end < len(text):
        short = text[:end]
        if len(terms(short) & focus) >= 3 and not re.search(
            r"\b(?:if|when|except|unless|below|above|for|during)\b", text[end:], re.IGNORECASE
        ):
            text = short
    return text
