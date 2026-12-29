import argparse
import re
from dataclasses import dataclass, replace
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.budget import guarded
from telco.candidates import Branches, Candidate, Reference, pool
from telco.generation import LabelGemma
from telco.meaning import equivalents, expand, features, measures, mentions
from telco.ranking import Profile, Signals
from telco.retrieval import HybridSearch
from telco.runner import run
from telco.spans import Span, cells, parse
from telco.structure import references
from telco.tabular import TABLE

QUALIFIER = re.compile(
    r"^(?:however|unless|except|otherwise|in that case|provided that|but |if so|in this case|this"
    r" does not apply)\b",
    re.IGNORECASE,
)
HEADING = re.compile(r"^\*\*([^*\n]{2,65}):\*\*\s+(.+)", re.MULTILINE)
QUOTED = re.compile(r'"([^"]{1,160})"')
CLAUSE = re.compile(r"^(?:#+\s+|\*\*)([\dA-Z]+(?:\.[\dA-Z]+)+)\b", re.MULTILINE)
FILLER = {
    "term",
    "entity",
    "value",
    "required",
    "defined",
    "completes",
    "requirement",
    "exact",
    "figure",
    "amount",
    "missing",
    "shall",
    "must",
    "which",
    "true",
    "false",
    "denotes",
    "expression",
    "following",
    "concept",
    "identify",
    "name",
}


def enriched(q: str) -> str:
    ref = Reference.parse(q)
    additional = expand(ref.stem)[len(ref.stem):]
    if not additional:
        return q
    return (
        (ref.stem + additional + " " + q[len(ref.stem):]).strip() if q.startswith(ref.stem) else q
    )


@dataclass(frozen=True)
class Anchor:
    text: str

    def score(self, body: str) -> float:
        signals = Signals.parse(self.text)
        score = signals.score(body)
        q = features(self.text) - FILLER
        score += 0.34 * len(features(body) & q) / max(1, len(q))
        num = measures(self.text)
        if num and num & measures(body):
            score += 0.25
        if set(signals.anchors) & {m.casefold() for m in CLAUSE.findall(body)}:
            score += 1.3
        if set(signals.anchors) & {m.casefold() for m in TABLE.findall(body)}:
            score += 0.5 * int("|" in body)
            for key in QUOTED.findall(self.text):
                if re.search(
                    r"^\|\s*" + re.escape(key) + r"\s*\|", body, re.MULTILINE | re.IGNORECASE
                ):
                    score += 1.2
        for _, definition in HEADING.findall(body):
            if len(definition) > 12 and definition.strip(". ").casefold() in self.text.casefold():
                return score + 2
        return score


DEFAULT_PROFILE = Profile(0.65, 5, 1.0)


def select(
    query: str, items: list[Candidate], profile: Profile = DEFAULT_PROFILE
) -> list[Candidate]:
    anchor = Anchor(query)
    return profile.shortlist(items, {c.doc: anchor.score(c.text) for c in items})


@dataclass(frozen=True)
class Search:
    base: HybridSearch
    path: Path
    profile: Profile

    def __call__(self, question: str) -> list[SearchResult]:
        query = Reference.parse(question).stem
        expanded = enriched(question)
        branches = Branches.search(self.base, self.path, expanded)
        if not branches:
            return self.base(question)
        cfg = (
            replace(self.profile, limit=max(8, self.profile.limit))
            if expanded != question or TABLE.search(query)
            else self.profile
        )
        selected = select(query, pool(branches), cfg)
        if not selected:
            return self.base(question)
        hits = {h.doc_id: h for h in branches.dense + branches.sparse}
        results = self.base.reranker.rerank(
            query, [hits[c.doc] for c in selected], top_k=len(selected)
        )
        by_id = {x.doc_id: x for x in results}
        ordered = [replace(c, score=float(by_id[c.doc].metadata["rerank_score"])) for c in selected]
        anchor = Anchor(query)
        ranked = cfg.rank(ordered, {c.doc: anchor.score(c.text) for c in ordered})
        return [by_id[c.doc] for c in ranked]


def focused_row(query: str, span: Span) -> str:
    if not span.header or not span.body.endswith("|"):
        return ""
    a = cells(span.body)
    labels = cells(span.header)
    if len(a) != len(labels) or not a[0]:
        return ""
    tables = TABLE.findall(query)
    if tables and not set(tables) & set(TABLE.findall(span.caption)):
        return ""
    if not (
        a[0] in QUOTED.findall(query)
        or (
            len(a[0]) >= 4
            and re.search(r"(?<!\w)" + re.escape(a[0]) + r"(?!\w)", query, re.IGNORECASE)
        )
    ):
        return ""
    columns = [
        idx
        for idx, name in enumerate(labels)
        if idx
        and name
        and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", query, re.IGNORECASE)
    ]
    if not columns:
        return ""
    return "\n".join(x for x in (span.caption, span.header, span.body) if x)


def contextual(q: str, hits: list[SearchResult]) -> str:
    ref = Reference.parse(q)
    stem = ref.stem
    targets = features(stem) - FILLER
    names = mentions(stem)
    amounts = measures(stem)
    anchored = set(ref.anchors)
    relevant = bool(anchored or names or amounts or expand(stem) != stem)
    weighted: dict[str, float] = {}
    named: set[str] = set()
    for i, hit in enumerate(hits):
        spans = list(parse(hit.text))
        for j, s in enumerate(spans):
            match = HEADING.match(s.body)
            if (
                match
                and len(match[2]) > 12
                and match[2].rstrip(". ").casefold() in stem.casefold()
                and count_tokens(s.body) <= 150
            ):
                return s.body
            if s.table:
                line = focused_row(stem, s)
                if line and count_tokens(line) <= 150:
                    named.add(line)
                continue
            if not relevant or len(s.body) < 16:
                continue
            bits = [s.body]
            if j and QUALIFIER.search(s.body) and spans[j - 1].caption == s.caption:
                bits.insert(0, spans[j - 1].body)
            if (
                j + 1 < len(spans)
                and spans[j + 1].caption == s.caption
                and QUALIFIER.search(spans[j + 1].body)
            ):
                bits.append(spans[j + 1].body)
            exact = bool(anchored & {m.casefold() for m in CLAUSE.findall(s.caption)})
            if s.caption and (exact or s.caption.endswith(":")):
                bits.insert(0, s.caption)
            text = "\n".join(bits)
            if count_tokens(text) > 150:
                continue
            matched = features(text) & targets
            if len(matched) < 2 and not exact:
                continue
            score = len(matched) / max(1, len(targets)) + 0.08 / (1 + i)
            score += 0.5 * len(names & mentions(text)) / max(1, len(names))
            score += 0.19 * bool(amounts and measures(text))
            score += 1.2 * exact
            if any(
                k in targets
                for k in (
                    "latency",
                    "delay",
                    "maximum",
                    "minimum",
                    "duration",
                    "length",
                    "time",
                    "size",
                )
            ) and measures(text):
                score += 0.2
            weighted[text] = max(score, weighted.get(text, 0.0))
    if len(named) == 1:
        return next(iter(named))
    values = references(q, hits, 150)
    if values:
        return values[0]
    if not weighted:
        return ""
    ranked = sorted(weighted, key=lambda k: -weighted[k])
    first = ranked[0]
    if weighted[first] < 0.37:
        return ""
    for text in ranked[1:]:
        if weighted[text] < weighted[first] * 0.74:
            break
        if not (features(text) & targets) - features(first) or text in first:
            continue
        if count_tokens(first + "\n" + text) <= 150:
            return first + "\n" + text
    return first


def evidence(q: ChallengeQuestion, hits: list[SearchResult]) -> str:
    base: str = (
        guarded(150)(q, hits, 4096)
        .input_prompt.partition("Passages:\n")[2]
        .rpartition("\n\nQuestion: " + q.question)[0]
    )
    stem = Reference.parse(q.question).stem
    targets = features(stem) - FILLER
    aliases = mentions(stem)
    high = len(targets & features(base)) / max(1, len(targets)) >= 0.76
    heading = bool(re.search(r"\b(?:defined|concept|definition|denotes)\b", stem, re.IGNORECASE))
    specific = bool(
        Reference.identifiers(stem)
        or heading
        or (aliases - mentions(base))
        or QUALIFIER.search(base)
    )
    if (
        high
        and not specific
        and not re.search(r"\b(?:unless|except|however|otherwise)\b", stem, re.IGNORECASE)
    ) and not any(
        base in h.text
        and re.search(
            r"^\s*(?:Unless|However|Except|Otherwise)\b", h.text.split(base, 1)[1], re.IGNORECASE
        )
        for h in hits
    ):
        return base
    if not specific and "|" in base:
        return base
    return contextual(q.question, hits) or base


def render(q: ChallengeQuestion, context: str, cap: int) -> Prompt:
    if not context.strip() or count_tokens(context) > 150:
        raise ValueError("Invalid evidence")
    extra = equivalents(context, " ".join((q.question, *q.options.values())))
    if extra and count_tokens(context + "\n" + extra) <= 150:
        context += "\n" + extra
    if q.options:
        options = "\n".join(f"{letter}. {text}" for letter, text in q.options.items())
        task = f"Options:\n{options}\n\nMatch values and units. Letter only."
    else:
        task = (
            "TRUE if supported, including equivalent wording or units. FALSE if entity, condition,"
            " negation or value conflicts."
        )
    text = f"Passages:\n{context}\n\nQuestion: {q.question}\n\n{task}"
    tokens = count_tokens(text)
    if tokens > min(cap, 4096):
        raise ValueError("Prompt exceeds capacity")
    return Prompt([{"role": "user", "content": text}], text, tokens, 1)


def prompt(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    return render(q, evidence(q, hits), cap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", default=Path("benchmarks/tuning/profile.json"), type=Path)
    args = parser.parse_args()
    run(args.questions, args.output, prompt, LabelGemma, profile=args.profile, factory=Search)
