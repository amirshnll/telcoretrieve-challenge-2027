import re
from decimal import Decimal

from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.candidates import Reference
from telco.eighth import FILLER, QUALIFIER
from telco.meaning import WORDS, expand, features, measures, mentions
from telco.spans import parse

NUM = {
    **WORDS,
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "eighty": "80",
    "hundred": "100",
}
DEN = {
    "half": 2,
    "quarter": 4,
    "fifth": 5,
    "tenth": 10,
    "twentieth": 20,
    "twenty-fifth": 25,
    "fortieth": 40,
    "fiftieth": 50,
    "hundredth": 100,
    "thousandth": 1000,
}
NEG = re.compile(
    r"\b(?:not|no|never|cannot|except|unless|neither|without|only|prohibited|forbidden|(?:at"
    r" (?:least|most))|(?:less|more|greater|lower|longer|shorter|higher|fewer) than)\b|[<>]=?",
    re.IGNORECASE,
)
FRAME = re.compile(r"\b(sub[\s-]?frame|frame)s?\b", re.IGNORECASE)
AMOUNT = r"(\d+(?:\.\d+)?)\s*(ms|us|µs|ns|s|milliseconds?|seconds?)"
METRIC = re.compile(
    r"\b(?:upper|lower|limit|time|duration|length|size|minimum|maximum|latency|delay|rate|bound|how"
    r" many|how long|interval|intervals|milliseconds?)\b",
    re.IGNORECASE,
)


def expand_units(text: str) -> str:
    def fraction(m: re.Match[str]) -> str:
        return format((Decimal(1000) / DEN[m[1].lower()]).normalize(), "f") + " ms"

    text = re.sub(
        r"\bone (" + "|".join(DEN) + r") of (?:a|one) second\b", fraction, text, flags=re.IGNORECASE
    )
    pattern = (
        r"(?<![\w-])("
        + "|".join(NUM)
        + r")\s+(milliseconds?|seconds?|minutes?|hours?|bits?|octets?|bytes?|ms|ns|us)\b"
    )
    return re.sub(
        pattern,
        lambda m: (
            NUM[m[1].lower()]
            + " "
            + {"millisecond": "ms", "milliseconds": "ms"}.get(m[2].lower(), m[2].lower())
        ),
        text,
        flags=re.IGNORECASE,
    )


def contrast(query: str) -> bool:
    return bool(NEG.search(query))


def rewrite(query: str) -> str:
    base = expand_units(query)
    lexicon = {
        r"\btransmission time intervals?\b": "TTI",
        r"\b(?:in )?(?:both|each) directions?\b": "uplink downlink",
        r"\b(?:frame|subframe)s?\b": "duration",
        r"\b(?:change|switch) rate\b": "mode adaptation",
        r"\blower bound\b": "at least",
        r"\bupper bound\b": "at most",
        r"\bvoice activity detection\b": "VAD",
        r"\bend.to.end\b": "end to end",
    }
    return " ".join(
        [expand(base), *(v for k, v in lexicon.items() if re.search(k, base, re.IGNORECASE))]
    )


def frame_clue(query: str, context: str) -> str:
    names = {re.sub(r"[\s-]", "", m.lower()) for m in FRAME.findall(query)}
    if len(names) != 1:
        return ""
    name = next(iter(names))
    role = r"\bsub[\s-]?frames?\b" if name == "subframe" else r"(?<!sub-)(?<!sub )\bframes?\b"
    patterns = [
        r"(?<![\w.+-])" + AMOUNT + r"\s*" + role,
        role + r"\s+(?:duration is|is|lasts?|of|takes?|has a duration of)\s+" + AMOUNT + r"\b",
    ]
    values = {
        n + " " + u
        for p in patterns
        for n, u in re.findall(p, expand_units(context), re.IGNORECASE)
    }
    return name + " = " + next(iter(values)) if len(values) == 1 else ""


def content(query: str) -> frozenset[str]:
    return (
        features(rewrite(Reference.parse(query).stem))
        - FILLER
        - {
            "how",
            "when",
            "what",
            "where",
            "can",
            "there",
            "it",
            "any",
            "each",
            "one",
            "must",
            "do",
            "may",
        }
    )


def needs_help(query: str, base: str) -> bool:
    words = content(query)
    if METRIC.search(query) and not measures(base):
        return True
    return bool(words and len(words & features(base)) / len(words) < 0.51)


def choose(query: str, hits: list[SearchResult], base: str, options: list[str]) -> str:
    if not hits:
        return base
    target = content(query)
    entities = mentions(query)
    dims = {m.dimension for m in measures(expand_units(" ".join([query, *options])))}
    want_frame = bool(FRAME.search(query))
    if not (want_frame or dims or needs_help(query, base)):
        return base

    def score(line: str) -> float:
        common = target & features(line)
        if (
            len(common) < 2
            and not (entities & mentions(line))
            and not (want_frame and frame_clue(query, line))
        ):
            return 0.0
        value = len(common) / max(1, len(target))
        value += 0.19 * len(entities & mentions(line)) / max(1, len(entities))
        sizes = measures(line)
        if dims and any(n.dimension in dims for n in sizes):
            value += 0.34
        if sizes and METRIC.search(query):
            value += 0.12
        if want_frame and frame_clue(query, line):
            value += 0.35
        return value

    best, prior = base, score(base)
    threshold = max(0.48, prior + 0.09)
    if base and not measures(base) and dims:
        threshold = max(0.42, prior - 0.08)
    for h in hits:
        entries = list(parse(h.text))
        for i, s in enumerate(entries):
            if s.table or len(s.body) < 15:
                continue
            chunk = [s.body]
            if i and QUALIFIER.search(s.body):
                chunk.insert(0, entries[i - 1].body)
            if i + 1 < len(entries) and QUALIFIER.search(entries[i + 1].body):
                chunk.append(entries[i + 1].body)
            piece = "\n".join(chunk)
            candidate = score(piece)
            if candidate > threshold and count_tokens(piece) <= 135:
                best, threshold = piece, candidate
    return best
