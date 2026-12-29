import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.candidates import Reference
from telco.conditional import Router, conditional
from telco.generation import LabelGemma
from telco.meaning import equivalents, features, measures
from telco.ranking import Profile, RankedSearch
from telco.reason import choose, content, contrast, expand_units, frame_clue, needs_help, rewrite
from telco.retrieval import HybridSearch
from telco.rowmatch import resolve
from telco.runner import run
from telco.tabular import TABLE


def merge(original: list[SearchResult], extra: list[SearchResult]) -> list[SearchResult]:
    ids = {h.doc_id for h in original}
    hits = original.copy()
    for hit in extra:
        if not hit.doc_id.startswith("Rel-19/"):
            raise ValueError("Invalid source")
        if hit.doc_id not in ids:
            ids.add(hit.doc_id)
            hits.append(hit)
        if len(hits) >= len(original) + 3:
            break
    return hits


@dataclass(frozen=True)
class Assisted:
    base: HybridSearch
    path: Path
    profile: Profile

    def __call__(self, q: str) -> list[SearchResult]:
        first = Router(self.base, self.path, self.profile)(q)
        ref = Reference.parse(q)
        stem = ref.stem
        if not ref.citation:
            return first
        updated = rewrite(stem)
        weak = needs_help(stem, "\n".join(h.text for h in first[:2]))
        if TABLE.search(stem):
            if resolve(stem, first):
                return first
            updated = " ".join(
                [*TABLE.findall(stem), *re.findall(r'"([^"]+)"', stem), updated, "table"]
            )
        elif (
            not weak
            and updated == stem
            or not weak
            and len(content(stem) & features(first[0].text)) >= 0.68 * max(1, len(content(stem)))
        ):
            return first
        elif updated == stem:
            updated = " ".join(sorted(content(stem)))
        if not updated.strip():
            return first
        spec = ref.citation.number + ref.citation.part
        series = "TR" if re.search(r"\bTR\s*" + re.escape(spec), q, re.IGNORECASE) else "TS"
        query = f"{updated} (According to 3GPP {series} {spec})"
        extra = RankedSearch(self.base, self.path, Profile(0.45, 8, self.profile.boost))(query)
        return merge(first, extra)


def concise(stem: str, body: str) -> str:
    if "|" in body or "\n" not in body or count_tokens(body) <= 44:
        return body
    lines = [line for line in body.splitlines() if line.strip()]
    if any(
        re.match(
            r"^(?:#|\*\*|however|unless|except|otherwise|in that case|provided that|but\b)",
            s,
            re.IGNORECASE,
        )
        for s in lines
    ):
        return body
    target = content(stem)

    def score(line: str) -> float:
        return len(features(line) & target) / max(1, len(target))

    best = max(lines, key=score)
    if score(best) >= 0.6 and all(
        not (features(s) & target) - features(best)
        and (not measures(s) or measures(s) <= measures(best))
        and not contrast(s)
        for s in lines
        if s != best
    ):
        return best
    return body


def passages(q: ChallengeQuestion, hits: list[SearchResult]) -> str:
    if not hits:
        raise ValueError("Empty retrieval")
    stem = Reference.parse(q.question).stem
    table = resolve(stem, hits)
    base: str = (
        conditional(q, hits[:5], 4096)
        .input_prompt.partition("Passages:\n")[2]
        .rpartition("\n\nQuestion: " + q.question)[0]
    )
    body = table or base
    if not table and "|" not in base:
        body = choose(stem, hits, base, list(q.options.values()))
        if body == base and len(hits) > 5 and needs_help(stem, base):
            other = (
                conditional(q, hits, 4096)
                .input_prompt.partition("Passages:\n")[2]
                .rpartition("\n\nQuestion: " + q.question)[0]
            )
            if len(content(stem) & features(other)) > len(content(stem) & features(base)):
                body = other
        body = concise(stem, body)
    hints = [
        frame_clue(stem, body),
        equivalents(body, expand_units(" ".join((stem, *q.options.values())))),
    ]
    for hint in hints:
        if hint and hint not in body and count_tokens(body + "\n" + hint) <= 150:
            body += "\n" + hint
    if not body or count_tokens(body) > 150:
        raise ValueError("Excessive evidence")
    return body


def prompt(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    text = passages(q, hits)
    choices = "".join(f"\n{k}. {v}" for k, v in q.options.items())
    if choices:
        task = "Letter only."
    elif contrast(q.question):
        task = "Check negation. TRUE or FALSE?"
    else:
        task = "TRUE or FALSE?"
    content = f"Passages:\n{text}\n\nQuestion: {q.question}{choices}\n{task}"
    tokens = count_tokens(content)
    if tokens > min(cap, 4096):
        raise ValueError("Prompt exceeds capacity")
    return Prompt([{"role": "user", "content": content}], content, tokens, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.replay:
        from telco.probe import experiment

        experiment(args.source, args.out, args.replay, prompt)
    else:
        run(
            args.source,
            args.out,
            prompt,
            LabelGemma,
            profile=Path("benchmarks/tuning/profile.json"),
            factory=Assisted,
        )
