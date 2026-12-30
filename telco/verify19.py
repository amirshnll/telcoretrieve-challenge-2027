import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.contrast12 import peaks
from telco.diagnose import Dataset
from telco.nineteen import Policy
from telco.reconcile import Snapshot
from telco.reliability import records
from telco.runner15 import Run
from telco.validation import Result, compare, intervals
from telco.verify16 import drift_counts


def context(q: ChallengeQuestion, text: str) -> str:
    new = "\n\n" + q.question
    old = "\n\nQuestion: " + q.question
    body, sep, end = text.rpartition(old if old in text else new)
    body = body.partition("Passages:\n")[2] if old in text else body
    if not sep or not body.strip() or any(v not in end for v in q.options.values()):
        raise ValueError("Missing or incomplete prompt")
    return body


def alignment(a: list[Snapshot], b: list[Snapshot]) -> dict[str, object]:
    info = drift_counts(a, b)
    if info["retrieval"] or any(
        x.prompt == y.prompt and x.answer != y.answer for x, y in zip(a, b, strict=True)
    ):
        raise ValueError("Evidence or inference drift")
    return info


def compare_groups(a: list[Result], b: list[Result]) -> dict[str, object]:
    pair = compare(a, b)
    return {**asdict(pair), "ci95": intervals(a, b)}


@dataclass(frozen=True)
class Option:
    mode: str
    correct: int
    floor: int
    tf: int
    public: int
    tokens: int


def choose(options: list[Option]) -> str:
    if len({x.mode for x in options}) != len(options) or any(
        not 0 <= x.correct <= 400
        or not 0 <= x.floor <= 200
        or not 0 <= x.tf <= 200
        or min(x.tokens, x.public) <= 0
        for x in options
    ):
        raise ValueError("Invalid trial")
    eligible = [x for x in options if x.public < 10000]
    if not eligible:
        raise ValueError("No feasible budget")
    return max(eligible, key=lambda x: (x.correct, x.floor, x.tf, -x.tokens, -x.public)).mode


def hits(s: Snapshot) -> list[SearchResult]:
    return [SearchResult(t, 0, {}, d) for t, d in zip(s.texts, s.ids, strict=True)]


def estimate(data: Dataset, source: list[Snapshot], policy: Policy) -> dict[str, int]:
    if len(source) != 100 or data.labels:
        raise ValueError("Expected unlabeled budget check")
    counts: Counter[str] = Counter()
    for q, s in zip(data.questions, source, strict=True):
        if q.id != s.key:
            raise ValueError("Source order mismatch")
        tag, p = policy.choose(q, hits(s), 4096)
        counts[tag] += 1
        counts["tokens"] += p.n_tokens
        counts["context"] += count_tokens(context(q, p.input_prompt))
    return dict(counts)


def inspect(root: Path, run: Run, data: Dataset, policy: Policy) -> dict[str, object]:
    out = root / run.name
    checked = audit(data.source, out)
    snap = Snapshot.load(out)
    info = json.loads((out / "metrics.json").read_text())
    if (info["mode"], info["source_run"], info["questions_sha256"]) != (
        run.mode,
        run.old,
        data.checksums["questions"],
    ):
        raise ValueError("Run metadata mismatch")
    if (
        len(records(out)) != len(snap)
        or info["tokens"] != checked["tokens"]
        or info["empty_answers"]
    ):
        raise ValueError("Missing predictions")
    journal = [json.loads(line) for line in (out / "routes.jsonl").read_text().splitlines()]
    route: Counter[str] = Counter()
    costs: Counter[str] = Counter()
    for q, s, r in zip(data.questions, snap, journal, strict=True):
        tag, p = policy.choose(q, hits(s), 4096)
        if r != {"id": q.id, "route": tag, "visible": len(s.ids)} or s.prompt != p.input_prompt:
            raise ValueError("Cannot reproduce prompt")
        route[tag] += 1
        costs["context"] += count_tokens(context(q, s.prompt))
        costs["over100"] += int(p.n_tokens > 100)
        costs["mc" if q.options else "tf"] += p.n_tokens
    result: dict[str, object] = {
        "audit": checked,
        "metrics": info,
        "routes": route,
        "costs": costs,
        "peaks": peaks(out),
    }
    if run.old:
        result["drift"] = alignment(Snapshot.load(root / run.old), snap)
    return result
