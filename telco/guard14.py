import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.balanced import prompt
from telco.diagnose import Dataset
from telco.fourteen import Policy
from telco.lab import replay
from telco.language14 import parse
from telco.polarity import QUOTED
from telco.tenth import select
from telco.validation import compare, read
from telco.verify14 import details


def route(q: ChallengeQuestion) -> str:
    stem = parse(q.question).stem
    if (
        not QUOTED.search(stem)
        or "____" in stem
        or re.search(r"\b(?:convert|conversion|express)\b", stem, re.IGNORECASE)
    ):
        return "natural"
    if re.search(r"\bdoes not (?:define|describe|refer to)\b", stem, re.IGNORECASE):
        return "concise"
    return "balanced"


def guarded(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
    name = route(q)
    if name == "balanced":
        return prompt(q, hits, cap)
    if name == "concise":
        return select(42)(q, hits, cap)
    return Policy("short")(q, hits, cap)


def plans() -> list[tuple[str, str, str]]:
    return [
        ("p14dev", "p14dev9", "dev"),
        ("p9set/natural", "p9natural9", "prev9"),
        ("p10set/blind", "p10oldblind", "old120"),
        ("p10set/reserve", "p10oldreserve", "old80"),
    ]


if __name__ == "__main__":
    root = Path("../runs")
    summary = {}
    for bank, source, name in plans():
        out = root / ("p14guard" + name)
        replay(root / bank, root / source, out, guarded)
        data = Dataset.load(root / bank)
        report = details(root, out.name, data, guarded)
        delta = compare(read(data, root / source), read(data, out))
        summary[name] = {
            "diagnostic": report,
            "vs9": asdict(delta),
            "routes": Counter(route(q) for q in data.questions),
        }
    (root / "p14guard.json").write_text(json.dumps(summary, indent=2) + "\n")
