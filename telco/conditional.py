import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.budget import guarded
from telco.candidates import Reference
from telco.eighth import FILLER, Search, enriched, evidence, render
from telco.focus import direct_evidence
from telco.generation import LabelGemma
from telco.meaning import equivalents, features
from telco.ranking import Profile, RankedSearch
from telco.retrieval import HybridSearch
from telco.runner import run
from telco.tabular import TABLE


def reference_only(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:as (?:specified|defined|described|given|stated)|according to|refer to|see)"
            r" in\s+(?:subclause|clause|section)\b",
            text,
            re.IGNORECASE,
        )
    )


@dataclass(frozen=True)
class Router:
    base: HybridSearch
    path: Path
    profile: Profile

    def __call__(self, q: str) -> list[SearchResult]:
        if reference_only(q) or not (
            TABLE.search(q)
            or enriched(q) != q
            or Reference.identifiers(q)
            or re.search(
                r"\b(?:define[sd]?|term|definition|concept|denotes|column)\b", q, re.IGNORECASE
            )
        ):
            return RankedSearch(self.base, self.path, self.profile)(q)
        return Search(self.base, self.path, self.profile)(q)


def conditional(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    previous = guarded(150)(q, hits, 4096)
    prior: str = previous.input_prompt.partition("Passages:\n")[2].rpartition(
        "\n\nQuestion: " + q.question
    )[0]
    stem = Reference.parse(q.question).stem
    target = features(stem) - FILLER
    coverage = len(target & features(prior)) / max(1, len(target))
    request = " ".join((stem, *q.options.values()))
    body = prior if reference_only(stem) and coverage >= 0.65 else evidence(q, hits)
    if (
        equivalents(body, request)
        or TABLE.search(stem)
        or (coverage < 0.55 and enriched(stem) != stem)
    ):
        return render(q, body, cap)
    if body == prior and previous.n_tokens <= cap:
        return previous
    return direct_evidence(q, [body], cap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.replay:
        from telco.probe import experiment

        experiment(args.questions, args.output, args.replay, conditional)
    else:
        run(
            args.questions,
            args.output,
            conditional,
            LabelGemma,
            profile=Path("benchmarks/tuning/profile.json"),
            factory=Router,
        )
