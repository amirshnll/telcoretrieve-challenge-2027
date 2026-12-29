import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
from typing import Self

from open_telco_rag.challenge.questions import load_questions
from open_telco_rag.types import SearchResult

from telco.candidates import Candidate
from telco.diagnostics import Evidence
from telco.ranking import Profile, Signals


def is_check(spec: str) -> bool:
    family = spec.split("-")[0]
    return int(sha256(("rank-v1/" + family).encode()).hexdigest(), 16) % 5 == 0


@dataclass(frozen=True)
class Trial:
    query: str
    items: list[Candidate]
    features: dict[str, float]
    support: set[str]
    kind: str
    check: bool


def features(query: str, items: list[Candidate]) -> dict[str, float]:
    signals = Signals.parse(query)
    return {c.doc: signals.score(c.text) for c in items}


@dataclass(frozen=True)
class Pool:
    records: dict[str, list[Candidate]]

    @classmethod
    def load(cls, path: Path, source: Path) -> Self:
        digest = sha256(source.read_bytes()).hexdigest()
        records: dict[str, list[Candidate]] = {}
        for q, line in zip(load_questions(source), path.read_text().splitlines(), strict=True):
            row = json.loads(line)
            if row["sha256"] != digest or row["id"] != q.id or q.question in records:
                raise ValueError("Pool mismatch")
            hits = [Candidate(**h) for h in row["hits"]]
            if (
                not hits
                or len({c.doc for c in hits}) != len(hits)
                or any(not c.doc.startswith("Rel-19/") for c in hits)
            ):
                raise ValueError("Invalid ranking")
            records[q.question] = hits
        return cls(records)

    def trials(self, data: Path) -> list[Trial]:
        rows = []
        for q, line in zip(
            load_questions(data / "questions.csv"),
            (data / "provenance.jsonl").read_text().splitlines(),
            strict=True,
        ):
            row = json.loads(line)
            if row["ID"] != q.id:
                raise ValueError("Misaligned source")
            candidates = self.records[q.question]
            ref = Evidence(row["doc"], row["evidence"])
            support = {c.doc for c in candidates if ref.contains(c.text)}
            rows.append(
                Trial(
                    q.question,
                    candidates,
                    features(q.question, candidates),
                    support,
                    row["kind"],
                    is_check(row["spec"]),
                )
            )
        return rows

    def replay(self, profile: Profile) -> Callable[[str], list[SearchResult]]:
        def retrieve(query: str) -> list[SearchResult]:
            if query not in self.records:
                raise ValueError("Unseen question")
            items = self.records[query]
            hits = profile.rank(items, features(query, items))
            return [SearchResult(c.text, 0.0, {"rerank_score": c.score}, c.doc) for c in hits]

        return retrieve


@dataclass(frozen=True)
class Result:
    profile: Profile
    n: int
    top: int
    five: int
    mrr: float
    candidates: int


def evaluate(rows: list[Trial], profile: Profile) -> Result:
    if not rows:
        raise ValueError("Empty split")
    ranks: list[int] = []
    costs = 0
    for row in rows:
        hits = profile.rank(row.items, row.features)
        ranks.append(next((i for i, h in enumerate(hits, 1) if h.doc in row.support), 0))
        costs += min(profile.limit, sum(c.rrf(profile.dense) > 0 for c in row.items))
    return Result(
        profile,
        len(rows),
        ranks.count(1),
        sum(r > 0 for r in ranks),
        sum(1 / r for r in ranks if r) / len(rows),
        costs,
    )


def select(results: list[Result]) -> Result:
    return max(
        results,
        key=lambda r: (
            r.five,
            r.mrr,
            -r.candidates,
            -r.profile.limit,
            -r.profile.boost,
            -abs(r.profile.dense - 0.5),
        ),
    )


def sweep(data: Path, cache: Path, out: Path) -> None:
    trials = Pool.load(cache, data / "questions.csv").trials(data)
    tuning = [t for t in trials if not t.check]
    check = [t for t in trials if t.check]
    settings = product(
        (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0), (5, 8, 12, 16, 24, 40), (0.0, 0.25, 0.6, 1.0)
    )
    grid = [evaluate(tuning, Profile(w, k, b)) for w, k, b in settings]
    best = select(grid).profile
    control = Profile(0.5, 40, 0)
    out.mkdir()
    (out / "profile.json").write_text(json.dumps(asdict(best), indent=2) + "\n")
    (out / "grid.json").write_text(json.dumps([asdict(r) for r in grid], indent=2) + "\n")
    report = {
        name: [asdict(evaluate(rows, p)) for p in (control, best)]
        for name, rows in {
            "tuning": tuning,
            "check": check,
            "all": trials,
            **{
                k: [t for t in trials if t.kind == k]
                for k in ("field", "actor", "quantity", "definition")
            },
        }.items()
    }
    (out / "retrieval.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    sweep(args.data, args.cache, args.out)
