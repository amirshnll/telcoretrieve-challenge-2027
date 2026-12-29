import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from open_telco_rag.challenge.questions import ChallengeQuestion

from telco.bank12 import separate
from telco.bank15 import previous, validate
from telco.contrast_audit import extract
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.language14 import parse
from telco.reliability import Record
from telco.synthesis import DOCUMENT, Fact, Item
from telco.validation import Result


def rotation(a: ChallengeQuestion, b: ChallengeQuestion, x: str, y: str) -> bool:
    if (
        a.question != b.question
        or a.options.keys() != b.options.keys()
        or sorted(a.options.values()) != sorted(b.options.values())
        or any(a.options[k] == b.options[k] for k in a.options)
    ):
        raise ValueError("Invalid permutation")
    return bool(a.options[x] == b.options[y])


def pair_stats(
    first: list[Result],
    second: list[Result],
    questions: list[ChallengeQuestion],
    partners: list[ChallengeQuestion],
) -> dict[str, int]:
    result: Counter[str] = Counter()
    for a, b, q, r in zip(first, second, questions, partners, strict=True):
        if (a.key, a.topic, a.kind, a.family) != (
            b.key,
            b.topic,
            b.kind,
            b.family,
        ) or a.truth == b.truth:
            raise ValueError("Pair drift")
        if q.options:
            if not rotation(q, r, a.truth, b.truth):
                raise ValueError("Changed correct value")
            result["consistent_choice"] += int(rotation(q, r, a.answer, b.answer))
            result["same_position"] += int(a.answer == b.answer)
        else:
            if r.options or {a.truth, b.truth} != {"TRUE", "FALSE"}:
                raise ValueError("Bad opposition")
            result["unchanged_binary"] += int(a.answer == b.answer)
            result["inverted_binary"] += int(not a.correct and not b.correct)
        result["both_correct"] += int(a.correct and b.correct)
        result[a.kind + "_both"] += int(a.correct and b.correct)
        result[a.kind] += 1
    return dict(result)


def chance(n: int) -> float:
    if n < 2:
        raise ValueError("Invalid choice count")
    return 1 / n


def fit(log: list[Record], truth: list[bool], counts: list[int]) -> float:
    numerator = denominator = 0.0
    for r, ok, n in zip(log, truth, counts, strict=True):
        distance = r.probability - chance(n)
        numerator += distance * (int(ok) - chance(n))
        denominator += distance**2
    return max(0.0, min(1.0, numerator / denominator)) if denominator else 1.0


def scale(log: list[Record], counts: list[int], alpha: float) -> list[Record]:
    if not 0 <= alpha <= 1:
        raise ValueError("Invalid reliability factor")
    return [
        replace(
            r, probability=chance(n) + alpha * (r.probability - chance(n)), margin=r.margin * alpha
        )
        for r, n in zip(log, counts, strict=True)
    ]


def rows(path: Path) -> list[Item]:
    data = Dataset.load(path)
    items = []
    for q, line in zip(
        data.questions, (path / "provenance.jsonl").read_text().splitlines(), strict=True
    ):
        raw = json.loads(line)
        if q.id != raw.pop("ID"):
            raise ValueError("Order mismatch")
        items.append(Item(Fact(**raw), q.question, q.options, data.labels[q.id]))
    return items


def audit_bank(root: Path) -> dict[str, object]:
    dev, old = previous(root)
    a, b = rows(root / "p15blind"), rows(root / "p15stress")
    if len(a) != 200:
        raise ValueError("Incomplete panel")
    facts = [x.fact for x in a]
    separate(facts, dev, old)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, (x, y, text) in enumerate(
        zip(a, b, Documents(DATABASE).read([f.doc for f in facts]), strict=True)
    ):
        validate(x, y)
        if not text or x.fact.evidence not in text:
            raise ValueError("Source mismatch")
        groups[x.fact.spec].append(i)
    db = next(Path("../data/db").glob("*fts.db"))
    values: dict[int, set[str]] = defaultdict(set)
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for doc, body in conn.execute("select doc_id,text from bm25_index"):
            m = DOCUMENT.fullmatch(doc)
            if not m:
                continue
            for i in groups.get(m[1] + "." + m[2] + (m[3] or ""), []):
                values[i].update(extract(facts[i], body))
    if any(values[i] != {f.value} for i, f in enumerate(facts)):
        raise ValueError("Ambiguous values")
    official = Dataset.load(root.parent / "data/Test.csv")
    if official.labels or {parse(q.question).stem for q in official.questions} & {
        parse(x.question).stem for x in a + b
    }:
        raise ValueError("Unexpected overlap")
    counts = Counter(str(len(q.options)) for q in official.questions)
    for batch in (a, b):
        if Counter(str(len(x.options)) for x in batch) != {k: 2 * v for k, v in counts.items()}:
            raise ValueError("Distribution drift")
        binary = Counter(x.answer for x in batch if not x.options)
        if binary != {"TRUE": 50, "FALSE": 50}:
            raise ValueError("Binary imbalance")
    return {
        "facts": len(facts),
        "variants": len(a + b),
        "families": len({f.family for f in facts}),
        "previous": len(old),
        "dev_overlap": 0,
        "official_stem_overlap": 0,
        "ambiguous": 0,
        "binary_pairs": 100,
        "permutations": 100,
    }


if __name__ == "__main__":
    root = Path("../runs")
    info = audit_bank(root)
    print(info)
    (root / "p15quality.json").write_text(json.dumps(info, indent=2) + "\n")
