import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from statistics import mean, median

from open_telco_rag.challenge.questions import ChallengeQuestion, load_questions
from open_telco_rag.challenge.tokens import count_tokens

from telco.candidates import Reference
from telco.meaning import VALUE

SUFFIX = re.compile(
    r"\s*\((?:according to|as per|based on)\s+(?:3GPP\s+)?(?:Rel(?:ease)?[-"
    r" ]?19\s*,?\s*)?((?:TS|TR)\s*\d\d\.\d{3}(?:-\d+)?)(?:\s+v19(?:\.\d+){1,2})?\s*\)[.?!]?\s*$",
    re.IGNORECASE,
)
PATTERNS = {
    "sequence": (
        r"\b(?:sequence|step|state diagram|flow chart|immediately after|directly"
        r" after|figure|transition)\b"
    ),
    "table": (
        r"\b(?:table|attribute|column|row|presence|cardinality|information element|data"
        r" type|parameter name|list of)\b"
    ),
    "numeric": (
        r"\b(?:how many|how long|what number|time"
        r" limit|frequency|length|size|duration|maximum|minimum|voltage|threshold|periodicity|how"
        r" much|bit rate|timer|octets?)\b"
    ),
    "definition": (
        r"\b(?:mean|means|definition|defined as|denotes?|stands? for|term|refers?"
        r" to|abbreviation|acronym|describe[sd]?|called)\b"
    ),
    "normative": (
        r"\b(?:shall|must|may|should|required|allowed|mandatory|prohibited|optional|permitted|need"
        r" not)\b"
    ),
    "entity": (
        r"\b(?:entity|function|node|component|protocol|interface|responsible|reference"
        r" point|server|message|service)\b"
    ),
    "condition": r"\b(?:under which|when|if|unless|except|condition|scenario)\b",
}


def normalized(text: str) -> str:
    return re.sub(r"[\u2010-\u2015\u2212]", "-", unicodedata.normalize("NFC", text)).translate(
        str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})
    )


def parse(question: str) -> Reference:
    text = normalized(question)
    m = SUFFIX.search(text)
    if not m:
        return Reference.parse(text)
    ref = Reference.parse(m[1])
    stem = text[: m.start()].strip()
    return Reference(stem, ref.citation, Reference.identifiers(stem))


def intent(stem: str, options: dict[str, str]) -> str:
    for label, pat in PATTERNS.items():
        if re.search(pat, stem, re.IGNORECASE):
            return label
    if VALUE.search(stem) or (
        options and sum(bool(re.search(r"\d", x)) for x in options.values()) > len(options) / 2
    ):
        return "numeric"
    return "general"


def profile(qs: list[ChallengeQuestion]) -> dict[str, object]:
    if not qs:
        raise ValueError("Empty profile")
    refs = [parse(q.question) for q in qs]
    sizes = [count_tokens(q.stem) for q in refs]
    return {
        "n": len(qs),
        "choices": Counter(str(len(q.options)) for q in qs),
        "intent": Counter(intent(x.stem, q.options) for x, q in zip(refs, qs, strict=True)),
        "mean_stem_tokens": mean(sizes),
        "median_stem_tokens": median(sizes),
        "suffix": sum(bool(SUFFIX.search(normalized(q.question))) for q in qs),
        "legacy_suffix_retained": sum(
            bool(SUFFIX.search(Reference.parse(q.question).stem)) for q in qs
        ),
        "quoted": sum('"' in r.stem for r in refs),
        "numbered_table": sum(
            bool(re.search(r"\btable\s+\d", x.stem, re.IGNORECASE)) for x in refs
        ),
        "gap": sum(bool(re.search(r"____|\[value\]", x.stem)) for x in refs),
        "unicode_changed": sum(normalized(q.question) != q.question for q in qs),
        "specs": len({r.citation for r in refs if r.citation}),
        "mc": sum(bool(q.options) for q in qs),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    result = profile(load_questions(a.source))
    print(result)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
