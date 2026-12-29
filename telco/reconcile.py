import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.budget import guarded
from telco.conditional import conditional
from telco.context_report import unpack
from telco.diagnose import Dataset
from telco.runner import Builder


@dataclass(frozen=True)
class Snapshot:
    key: str
    ids: list[str]
    texts: list[str]
    prompt: str
    answer: str

    @classmethod
    def load(cls, run: Path) -> list[Self]:
        records = [json.loads(line) for line in (run / "trace.jsonl").read_text().splitlines()]
        return [
            cls(r["id"], r["evidence"], r["retrieved_texts"], r["input_prompt"], r["answer"])
            for r in records
        ]


def verify_prompt(q: ChallengeQuestion, row: Snapshot, builder: Builder) -> int:
    hits = [SearchResult(t, 0, {}, d) for t, d in zip(row.texts, row.ids, strict=True)]
    built = builder(q, hits, 4096)
    if row.key != q.id or built.input_prompt != row.prompt:
        raise ValueError(f"Different prompt for {q.id}")
    return unpack(row.prompt, q.question, 150).context


def classify(a: Snapshot, b: Snapshot) -> str:
    if a.key != b.key:
        raise ValueError("Mismatched IDs")
    if a.ids == b.ids and a.texts == b.texts:
        return "unchanged" if a.prompt == b.prompt else "prompt_only"
    return "retrieval_only" if a.prompt == b.prompt else "retrieval_and_prompt"


def check(source: Path, before: Path, after: Path) -> dict[str, object]:
    data = Dataset.load(source)
    for folder in (before, after):
        audit(data.source, folder)
    routes: Counter[str] = Counter()
    changed: Counter[str] = Counter()
    gained: Counter[str] = Counter()
    lost: Counter[str] = Counter()
    max_old = max_new = 0
    for q, a, b in zip(data.questions, Snapshot.load(before), Snapshot.load(after), strict=True):
        max_old = max(max_old, verify_prompt(q, a, guarded(150)))
        max_new = max(max_new, verify_prompt(q, b, conditional))
        route = classify(a, b)
        routes[route] += 1
        if a.answer != b.answer:
            changed[route] += 1
            if q.id in data.labels:
                if a.answer == data.labels[q.id]:
                    lost[route] += 1
                if b.answer == data.labels[q.id]:
                    gained[route] += 1
    return {
        "count": len(data.questions),
        "reference_labels": len(data.labels),
        "max_evidence": [max_old, max_new],
        "routes": routes,
        "changed": changed,
        "gained": gained,
        "lost": lost,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.root
    groups = {
        "blind": ("p8bank3/blind", "p8beforeblind", "p8blindrun"),
        "regression": ("bank04/holdout", "p7guard150", "p8holdout"),
        "close": ("p7pairs/close", "p7newclose", "p8close"),
        "rewrite": ("p7pairs/rewrite", "p7newrewrite", "p8rewrite"),
        "official": ("../data/Test.csv", "public04", "p8public"),
    }
    summary = {}
    for name, (bank, left, right) in groups.items():
        summary[name] = check(root / bank, root / left, root / right)
        print(name, summary[name], flush=True)
    with args.output.open("x") as stream:
        print(json.dumps(summary, indent=2), file=stream)
