import argparse
import re
from pathlib import Path
from random import Random

from telco.diagnose import DATABASE
from telco.documents import Documents
from telco.synthesis import Fact, Item, export

REFERENCES = (
    ("22.096", "22_series/22096-j00.md", 19),
    ("24.022", "24_series/24022-j00.md", 68),
    ("33.107", "33_series/33107-j00.md", 374),
    ("48.018", "48_series/48018-j00.md", 332),
    ("44.060", "44_series/44060-j00.md", 2167),
    ("36.523-1", "36_series/36523-1.md", 26670),
)
CODE = "Rel-19/26_series/26264-j20.md::otel-0.6b::"


def conditions(spec: str, doc: str, text: str) -> list[Item]:
    lines = re.findall(
        r"\bThe [a-zA-Z0-9 -]{2,45} shall (?!not)[a-zA-Z0-9 /()-]{8,90},? unless [a-zA-Z0-9"
        r" /()-]{7,75}\.",
        text,
    )
    if len(lines) != 1:
        raise ValueError("No unique exception")
    base, cond = lines[0][:-1].split(" unless ")
    base = base.rstrip(",")
    fact = Fact(doc, spec, "actor", base, cond, lines[0])
    citation = f" (According to 3GPP TS {spec})"
    return [
        Item(fact, f'The rule "{base}" has an exception when {cond}.' + citation, {}, "TRUE"),
        Item(
            fact,
            f'The rule "{base}" explicitly applies without exception even when {cond}.' + citation,
            {},
            "FALSE",
        ),
    ]


def links(first: str, second: str) -> list[Item]:
    if not re.search(r"Table 7\.4-1:.*?\n\| subtype \|[^\n]*Table 7\.4-2\b", first, re.DOTALL):
        raise ValueError("Wrong link")
    if "Table 7.4-2:" not in second:
        raise ValueError("Missing target")
    matches = re.findall(
        r"^\| ([1-4]) \| ([A-Z]+) \|$", second.split("Table 7.4-2:")[1], re.MULTILINE
    )
    if (
        len(matches) != 4
        or len({v for _, v in matches}) != 4
        or sorted(i for i, _ in matches) != list("1234")
    ):
        raise ValueError("Expected distinct message codes")
    values = [v for _, v in sorted(matches)]
    items = []
    for i, correct in enumerate(values):
        stem = (
            "For subtype in Table 7.4-1, follow its reference to the allowed values. For value"
            f' "{i + 1}"'
        )
        citation = " (According to 3GPP TS 26.264)"
        fact = Fact(CODE + "100", "26.264", "field", stem, correct, f"| {i + 1} | {correct} |")
        assert fact.evidence in second
        options = values.copy()
        idx = (2, 0, 3, 1)[i]
        options[i], options[idx] = options[idx], options[i]
        items.append(
            Item(
                fact,
                stem + ", what is the message name?" + citation,
                dict(zip("ABCD", options, strict=True)),
                "ABCD"[idx],
            )
        )
        value = correct if i % 2 else values[i + 1]
        items.append(
            Item(
                fact,
                stem + f", the message name is {value}." + citation,
                {},
                "TRUE" if correct == value else "FALSE",
            )
        )
    return items


def make(out: Path) -> None:
    ids = [f"Rel-19/{fn}::otel-0.6b::{i}" for _, fn, i in REFERENCES]
    texts = Documents(DATABASE).read([*ids, CODE + "99", CODE + "100"])
    items = []
    for (spec, _, _), doc, text in zip(REFERENCES, ids, texts[:-2], strict=True):
        items.extend(conditions(spec, doc, text or ""))
    items.extend(links(texts[-2] or "", texts[-1] or ""))
    Random(2027).shuffle(items)
    export(out, items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    make(parser.parse_args().out)
